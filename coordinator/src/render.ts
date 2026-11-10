// Distributed rendering (docs/distributed-rendering.md): the sheet mirror, render jobs
// for volunteers' clients, and the reviewer's side of checking their renders.

export interface RenderEnv {
  DB: D1Database;
  BUCKET: R2Bucket;
  RENDER_LEASE_SECONDS?: string;
  RENDER_CHECK_RATE?: string;
  MIRROR_AHEAD?: string;
}

type Sheet = { name: string; file: string; size_mb: number; url: string; mirrored: number };
type JobFrame = { id: string; kind: "render" | "check" };

// renders are kept at Blender's full size (project.json render_px): the GPT version paints from all
// of it, the main map's painters shrink it to the 1024 px frame
export const RENDER_PX = 2048;
export const MAX_JOB_FRAMES = 48;
export const MAX_RENDER_BYTES = 12 * 1024 * 1024;
// a render with no checked neighbour waits this long before someone else is asked to render it too
export const SECOND_OPINION_AFTER = 6 * 3600;
const MAX_MIRROR_TRIES = 5;
const MIRROR_STALE = 1800;

const now = () => Math.floor(Date.now() / 1000);
const json = (data: unknown, status = 200) => Response.json(data, { status });
const err = (status: number, message: string) => json({ error: message }, status);
const leaseSeconds = (env: RenderEnv) => +(env.RENDER_LEASE_SECONDS || 3600);

// statuses of frames that already have their input (a render anyone can paint from)
export const HAS_INPUT = "('pending', 'claimed', 'submitted', 'accepted')";

/** SQL condition: frame f can go into a render job for volunteer ?v at time ?t. */
const RENDERABLE = `(f.render_job IS NULL OR f.render_until < ?2) AND (
  f.status = 'waiting_input'
  OR (f.status = 'rendered' AND f.updated < ?2 - ${SECOND_OPINION_AFTER}
      AND NOT EXISTS (SELECT 1 FROM renders r WHERE r.frame_id = f.id AND r.volunteer_id = ?1)
      AND (SELECT COUNT(*) FROM renders r WHERE r.frame_id = f.id AND r.verdict IS NULL) < 3))`;
/** SQL condition: every sheet frame f needs is in the JSON list ?3. */
const SHEETS_IN = `NOT EXISTS (SELECT 1 FROM frame_sheets fs WHERE fs.frame_id = f.id
  AND fs.sheet NOT IN (SELECT value FROM json_each(?3)))`;
/** SQL condition: every sheet frame f needs is mirrored. */
const ALL_MIRRORED = `NOT EXISTS (SELECT 1 FROM frame_sheets fs JOIN sheets s ON s.name = fs.sheet
  WHERE fs.frame_id = f.id AND s.mirrored != 1)`;

// ------------------------------------------------------------------ volunteers

export async function claimRenderJob(req: Request, env: RenderEnv, volunteerId: number): Promise<Response> {
  const body = (await req.json().catch(() => ({}))) as { have?: unknown };
  const have = Array.isArray(body.have) ? body.have.filter((s) => typeof s === "string").slice(0, 200) : [];
  const t = now();
  const db = env.DB;

  // The views are rendered one after another (priorities put the first view's frames ahead), so a
  // job only holds frames of the first view that still has frames to hand out.
  const lead = await db.prepare(`SELECT f.view FROM frames f WHERE ${RENDERABLE} ORDER BY f.priority DESC LIMIT 1`)
    .bind(volunteerId, t).first<{ view: string }>();
  if (!lead) return new Response(null, { status: 204 });
  const view = lead.view;

  // Prefer frames the client can render from sheets it already has; otherwise start from the most
  // central frame without a render (one whose sheets are all mirrored, if there is one).
  let set: string[] = [];
  if (have.length) {
    const f = await db.prepare(`SELECT f.id FROM frames f WHERE ${RENDERABLE} AND ${SHEETS_IN} AND f.view = ?4 LIMIT 1`)
      .bind(volunteerId, t, JSON.stringify(have), view).first();
    if (f) set = have;
  }
  if (!set.length) {
    const seed = await db.prepare(
      `SELECT f.id FROM frames f WHERE ${RENDERABLE} AND f.view = ?3 ORDER BY ${ALL_MIRRORED} DESC, f.priority DESC, f.j, f.i LIMIT 1`)
      .bind(volunteerId, t, view).first<{ id: string }>();
    if (!seed) return new Response(null, { status: 204 });
    const { results } = await db.prepare("SELECT sheet FROM frame_sheets WHERE frame_id = ?").bind(seed.id).all<{ sheet: string }>();
    set = [...new Set([...results.map((r) => r.sheet), ...have])];
  }

  const jobId = crypto.randomUUID();
  const until = t + leaseSeconds(env);
  const picked = await db.prepare(
    `UPDATE frames SET render_job = ?4, render_until = ?5
     WHERE id IN (SELECT f.id FROM frames f WHERE ${RENDERABLE} AND ${SHEETS_IN} AND f.view = ?6
                  ORDER BY f.priority DESC, f.j, f.i LIMIT ${MAX_JOB_FRAMES})
     RETURNING id, view, i, j`).bind(volunteerId, t, JSON.stringify(set), jobId, until, view)
    .all<{ id: string; view: string; i: number; j: number }>();
  const frames: (JobFrame & { view: string; i: number; j: number })[] = picked.results.map((f) => ({ ...f, kind: "render" }));
  if (!frames.length) return new Response(null, { status: 204 });

  // Now and then, also re-render a frame someone else rendered from these sheets, to check them.
  if (Math.random() < +(env.RENDER_CHECK_RATE || 0.1)) {
    const c = await db.prepare(
      `SELECT f.id, f.view, f.i, f.j FROM frames f
       WHERE f.status IN ${HAS_INPUT} AND ${SHEETS_IN}
         AND EXISTS (SELECT 1 FROM renders r WHERE r.frame_id = f.id AND r.kind = 'render' AND r.verdict = 'accepted' AND r.volunteer_id != ?1)
         AND NOT EXISTS (SELECT 1 FROM renders r WHERE r.frame_id = f.id AND r.kind = 'check')
       ORDER BY RANDOM() LIMIT 1`).bind(volunteerId, t, JSON.stringify(set)).first<{ id: string; view: string; i: number; j: number }>();
    if (c) frames.push({ ...c, kind: "check" });
  }

  const ids = frames.map((f) => f.id);
  const { results: sheets } = await db.prepare(
    `SELECT s.name, s.file, s.size_mb, s.url, s.mirrored FROM sheets s
     WHERE s.name IN (SELECT DISTINCT sheet FROM frame_sheets WHERE frame_id IN (SELECT value FROM json_each(?)))
     ORDER BY s.rank`).bind(JSON.stringify(ids)).all<Sheet>();
  await db.prepare("INSERT INTO render_jobs (id, volunteer_id, frames, created, expires) VALUES (?, ?, ?, ?, ?)")
    .bind(jobId, volunteerId, JSON.stringify(frames.map(({ id, kind }) => ({ id, kind }))), t, until).run();
  return json({
    job_id: jobId, until, frames,
    sheets: sheets.map((s) => ({ name: s.name, file: s.file, size_mb: s.size_mb, ipr_url: s.url,
                                 mirror_url: s.mirrored === 1 ? `/api/sheet/${s.name}` : null })),
  });
}

async function ownJob(env: RenderEnv, volunteerId: number, jobId: string) {
  return env.DB.prepare("SELECT frames, done FROM render_jobs WHERE id = ? AND volunteer_id = ?")
    .bind(jobId, volunteerId).first<{ frames: string; done: number }>();
}

export async function renderHeartbeat(env: RenderEnv, volunteerId: number, jobId: string): Promise<Response> {
  const until = now() + leaseSeconds(env);
  const job = await env.DB.prepare("UPDATE render_jobs SET expires = ? WHERE id = ? AND volunteer_id = ? AND done = 0 RETURNING id")
    .bind(until, jobId, volunteerId).first();
  if (!job) return err(404, "Unknown or finished render job");
  await env.DB.prepare("UPDATE frames SET render_until = ? WHERE render_job = ?").bind(until, jobId).run();
  return json({ until });
}

/** The client is done with a job (finished, or stopping): free the frames it didn't render. */
export async function renderDone(env: RenderEnv, volunteerId: number, jobId: string): Promise<Response> {
  const job = await ownJob(env, volunteerId, jobId);
  if (!job) return err(404, "Unknown render job");
  await env.DB.batch([
    env.DB.prepare("UPDATE render_jobs SET done = 1 WHERE id = ?").bind(jobId),
    env.DB.prepare("UPDATE frames SET render_job = NULL, render_until = NULL WHERE render_job = ?").bind(jobId),
  ]);
  return json({ ok: true });
}

/** Width and height of a baseline or progressive JPEG, from its frame header. */
export function jpegSize(b: Uint8Array): [number, number] | null {
  if (b[0] !== 0xff || b[1] !== 0xd8) return null;
  let k = 2;
  while (k + 9 < b.length) {
    if (b[k] !== 0xff) return null;
    let m = b[k + 1];
    while (m === 0xff && k + 2 < b.length) { k++; m = b[k + 1]; }
    if (m === 0x01 || (m >= 0xd0 && m <= 0xd8)) { k += 2; continue; }
    const len = (b[k + 2] << 8) | b[k + 3];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc)
      return [(b[k + 7] << 8) | b[k + 8], (b[k + 5] << 8) | b[k + 6]];
    k += 2 + len;
  }
  return null;
}

export async function uploadRender(req: Request, env: RenderEnv, volunteerId: number, jobId: string, frameId: string): Promise<Response> {
  const job = await ownJob(env, volunteerId, jobId);
  if (!job) return err(404, "Unknown render job");
  const entry = (JSON.parse(job.frames) as JobFrame[]).find((f) => f.id === frameId);
  if (!entry) return err(404, "This frame isn't part of your render job");
  if (entry.kind === "render") {
    const f = await env.DB.prepare("SELECT status, render_job FROM frames WHERE id = ?").bind(frameId)
      .first<{ status: string; render_job: string | null }>();
    if (!f || !["waiting_input", "rendered"].includes(f.status) || f.render_job !== jobId)
      return err(409, "This frame was rendered by someone else in the meantime");
  }
  const bytes = new Uint8Array(await req.arrayBuffer());
  if (bytes.length > MAX_RENDER_BYTES) return err(413, "Render is too large");
  const size = jpegSize(bytes);
  if (!size || size[0] !== RENDER_PX || size[1] !== RENDER_PX) return err(400, `Upload the render as a ${RENDER_PX} px JPEG`);

  const key = `renders/${frameId}/${jobId}.jpg`;
  await env.BUCKET.put(key, bytes, { httpMetadata: { contentType: "image/jpeg" } });
  const t = now();
  const stmts = [env.DB.prepare(
    `INSERT INTO renders (frame_id, job_id, volunteer_id, kind, r2_key, blender, seconds, created)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (job_id, frame_id) DO NOTHING`,
  ).bind(frameId, jobId, volunteerId, entry.kind, key, (req.headers.get("x-blender") || "").slice(0, 40),
         +(req.headers.get("x-seconds") || 0), t)];
  if (entry.kind === "render") stmts.push(env.DB.prepare(
    `UPDATE frames SET status = 'rendered', render_job = NULL, render_until = NULL, updated = ?
     WHERE id = ? AND render_job = ? AND status IN ('waiting_input', 'rendered')`).bind(t, frameId, jobId));
  await env.DB.batch(stmts);
  return json({ ok: true });
}

/** A mirrored sheet ZIP, with Range support so interrupted downloads can resume. */
export async function serveSheet(req: Request, env: RenderEnv, name: string): Promise<Response> {
  const s = await env.DB.prepare("SELECT file FROM sheets WHERE name = ? AND mirrored = 1").bind(name).first<{ file: string }>();
  if (!s) return err(404, "This sheet isn't mirrored; download it from IPR");
  const ranged = req.headers.has("range");
  if (ranged) {
    // R2 fails on a range that starts past the end; a resumed download that was already complete asks for one
    const start = /^bytes=(\d+)-$/.exec(req.headers.get("range") || "");
    const head = start && await env.BUCKET.head(`sheets/${s.file}`);
    if (head && +start![1] >= head.size)
      return new Response(null, { status: 416, headers: { "content-range": `bytes */${head.size}` } });
  }
  const obj = await env.BUCKET.get(`sheets/${s.file}`, ranged ? { range: req.headers } : undefined);
  if (!obj) return err(404, "This sheet isn't mirrored; download it from IPR");
  const headers = new Headers({ "content-type": "application/zip", "accept-ranges": "bytes", etag: obj.httpEtag });
  const r = obj.range as { offset?: number; length?: number } | undefined;
  if (ranged && r && r.offset !== undefined) {
    const length = r.length ?? obj.size - r.offset;
    headers.set("content-range", `bytes ${r.offset}-${r.offset + length - 1}/${obj.size}`);
    headers.set("content-length", String(length));
    return new Response(obj.body, { status: 206, headers });
  }
  headers.set("content-length", String(obj.size));
  return new Response(obj.body, { headers });
}

// ----------------------------------------------------------------------- admin

/** Register the sheets from plan/sheets.json, in download order; keeps what is already mirrored. */
export async function adminSheets(req: Request, env: RenderEnv): Promise<Response> {
  const sheets = (await req.json()) as { name: string; file: string; size_mb: number; url: string }[];
  if (!Array.isArray(sheets) || sheets.some((s) => !/^\d+-\d+$/.test(s.name) || !/^ML-\d+-\d+\.zip$/.test(s.file) ||
      typeof s.size_mb !== "number" || !/^https:\/\//.test(s.url)))
    return err(400, "Send the sheets from plan/sheets.json");
  const stmts = sheets.map((s, rank) => env.DB.prepare(
    `INSERT INTO sheets (name, file, size_mb, url, rank, updated) VALUES (?, ?, ?, ?, ?, ?)
     ON CONFLICT(name) DO UPDATE SET file = excluded.file, size_mb = excluded.size_mb, url = excluded.url, rank = excluded.rank`,
  ).bind(s.name, s.file, s.size_mb, s.url, rank, now()));
  for (let k = 0; k < stmts.length; k += 100) await env.DB.batch(stmts.slice(k, k + 100));
  return json({ sheets: sheets.length });
}

/** Renders waiting for the reviewer, with what each can be compared to. */
export async function pendingRenders(env: RenderEnv): Promise<Response> {
  const { results } = await env.DB.prepare(
    `SELECT r.id, r.frame_id, r.kind, r.volunteer_id, v.name, r.blender, f.view, f.i, f.j
     FROM renders r JOIN volunteers v ON v.id = r.volunteer_id JOIN frames f ON f.id = r.frame_id
     WHERE r.verdict IS NULL ORDER BY r.id LIMIT 100`).all<{ id: number; frame_id: string; kind: string; volunteer_id: number; view: string; i: number; j: number }>();
  if (!results.length) return json([]);
  const [neighbours, others] = await env.DB.batch<Record<string, unknown>>(results.flatMap((r) => [
    env.DB.prepare(
      `SELECT id, i - ?3 AS di, j - ?4 AS dj FROM frames WHERE view = ?1 AND id != ?2 AND status IN ${HAS_INPUT}
       AND i BETWEEN ?3 - 1 AND ?3 + 1 AND j BETWEEN ?4 - 1 AND ?4 + 1`).bind(r.view, r.frame_id, r.i, r.j),
    env.DB.prepare(
      `SELECT id, verdict FROM renders WHERE frame_id = ? AND id != ? AND volunteer_id != ? AND kind = 'render'
       AND (verdict IS NULL OR verdict = 'accepted')`).bind(r.frame_id, r.id, r.volunteer_id),
  ])).then((all) => [all.filter((_, k) => k % 2 === 0), all.filter((_, k) => k % 2 === 1)]);
  return json(results.map((r, k) => ({ ...r, neighbours: neighbours[k].results, others: others[k].results })));
}

export async function serveRender(env: RenderEnv, id: number): Promise<Response> {
  const r = await env.DB.prepare("SELECT r2_key FROM renders WHERE id = ?").bind(id).first<{ r2_key: string }>();
  const obj = r && await env.BUCKET.get(r.r2_key);
  if (!obj) return err(404, "Not found");
  return new Response(obj.body, { headers: { "content-type": "image/jpeg", "cache-control": "no-store" } });
}

export async function adminRenderVerdict(req: Request, env: RenderEnv, id: number): Promise<Response> {
  const { verdict, scores } = (await req.json()) as { verdict: string; scores?: unknown };
  const r = await env.DB.prepare("SELECT frame_id, volunteer_id, kind, r2_key, verdict FROM renders WHERE id = ?").bind(id)
    .first<{ frame_id: string; volunteer_id: number; kind: string; r2_key: string; verdict: string | null }>();
  if (!r) return err(404, "Unknown render");
  const allowed = r.kind === "render" ? ["accepted", "rejected"] : ["match", "mismatch"];
  if (!allowed.includes(verdict)) return err(400, `Verdict must be one of ${allowed.join(", ")}`);
  if (r.verdict !== null)
    return r.verdict === verdict ? json({ ok: true }) : err(409, "This render already has a different verdict");

  const t = now();
  if (verdict === "accepted") {
    // the render becomes the frame's input, unless another render of it was accepted first
    const f = await env.DB.prepare("SELECT status FROM frames WHERE id = ?").bind(r.frame_id).first<{ status: string }>();
    if (f?.status === "rendered") {
      const obj = await env.BUCKET.get(r.r2_key);
      if (!obj) return err(500, "The render is missing from storage");
      await env.BUCKET.put(`inputs/${r.frame_id}.jpg`, await obj.arrayBuffer(), { httpMetadata: { contentType: "image/jpeg" } });
    }
  }
  const good = verdict === "accepted" || verdict === "match";
  const unreviewed = "EXISTS (SELECT 1 FROM renders WHERE id = ? AND verdict IS NULL)";
  const stmts = [env.DB.prepare(
    `UPDATE volunteers SET ${good ? "rendered = rendered + 1" : "render_rejected = render_rejected + 1"} WHERE id = ? AND ${unreviewed}`,
  ).bind(r.volunteer_id, id)];
  if (verdict === "accepted") stmts.push(env.DB.prepare(
    `UPDATE frames SET status = 'pending', updated = ? WHERE id = ? AND status = 'rendered' AND ${unreviewed}`).bind(t, r.frame_id, id));
  if (verdict === "rejected") stmts.push(env.DB.prepare(
    // back to the pool unless another render of the frame is still waiting for its check
    `UPDATE frames SET status = 'waiting_input', updated = ? WHERE id = ? AND status = 'rendered' AND ${unreviewed}
     AND NOT EXISTS (SELECT 1 FROM renders WHERE frame_id = ? AND id != ? AND verdict IS NULL)`).bind(t, r.frame_id, id, r.frame_id, id));
  stmts.push(
    env.DB.prepare(`UPDATE volunteers SET blocked = 1 WHERE id = ? AND render_rejected >= 3 AND render_rejected > rendered / 5 AND ${unreviewed}`)
      .bind(r.volunteer_id, id),
    env.DB.prepare("UPDATE renders SET verdict = ?, scores = ? WHERE id = ? AND verdict IS NULL").bind(verdict, JSON.stringify(scores ?? null), id),
    env.DB.prepare("SELECT verdict FROM renders WHERE id = ?").bind(id),
  );
  const applied = await env.DB.batch<{ verdict: string }>(stmts);
  return applied[applied.length - 1].results[0].verdict === verdict
    ? json({ ok: true }) : err(409, "This render already has a different verdict");
}

// ---------------------------------------------------------------------- mirror

/** Fetch an IPR share link the way curl -L with a cookie jar does: SharePoint sets a cookie on its redirect. */
async function fetchShareLink(url: string): Promise<Response> {
  let cookies = "";
  for (let hop = 0; hop < 8; hop++) {
    const res = await fetch(url, { redirect: "manual", headers: cookies ? { cookie: cookies } : {} });
    const set = res.headers.getSetCookie?.() ?? [];
    if (set.length) cookies = [...cookies.split("; ").filter(Boolean), ...set.map((c) => c.split(";")[0])].join("; ");
    const next = res.headers.get("location");
    if (res.status >= 300 && res.status < 400 && next) {
      await res.body?.cancel();
      url = new URL(next, url).toString();
      continue;
    }
    return res;
  }
  throw new Error("too many redirects");
}

/**
 * One step of the mirror: delete sheets no unrendered frame needs any more, then copy the next
 * needed sheet from IPR to R2, unless the mirror is already MIRROR_AHEAD sheets ahead.
 * Returns what it did, for the admin endpoint and the logs.
 */
export async function mirrorStep(env: RenderEnv): Promise<Record<string, unknown>> {
  const db = env.DB;
  const t = now();
  const needed = `EXISTS (SELECT 1 FROM frame_sheets fs JOIN frames f ON f.id = fs.frame_id
                  WHERE fs.sheet = s.name AND f.status IN ('waiting_input', 'rendered'))`;
  const { results: done } = await db.prepare(`SELECT s.name, s.file FROM sheets s WHERE s.mirrored = 1 AND NOT ${needed}`)
    .all<{ name: string; file: string }>();
  for (const s of done) {
    await env.BUCKET.delete(`sheets/${s.file}`);
    await db.prepare("UPDATE sheets SET mirrored = 2, updated = ? WHERE name = ?").bind(t, s.name).run();
  }

  const ahead = await db.prepare("SELECT COUNT(*) AS n FROM sheets WHERE mirrored = 1").first<{ n: number }>();
  if ((ahead?.n ?? 0) >= +(env.MIRROR_AHEAD || 40)) return { removed: done.length, mirrored: null, reason: "far enough ahead" };
  const s = await db.prepare(
    `UPDATE sheets SET mirroring_since = ?1, tries = tries + 1
     WHERE name = (SELECT s.name FROM sheets s WHERE s.mirrored = 0 AND s.tries < ${MAX_MIRROR_TRIES}
                   AND (s.mirroring_since IS NULL OR s.mirroring_since < ?1 - ${MIRROR_STALE}) AND ${needed}
                   ORDER BY s.rank LIMIT 1)
     RETURNING name, file, size_mb, url`).bind(t).first<Sheet>();
  if (!s) return { removed: done.length, mirrored: null, reason: "nothing to mirror" };

  const key = `sheets/${s.file}`;
  try {
    const res = await fetchShareLink(s.url);
    const length = +(res.headers.get("content-length") || 0);
    if (res.status !== 200 || !res.body) throw new Error(`IPR answered ${res.status}`);
    const mb = length / 2 ** 20;
    if (Math.abs(mb - s.size_mb) > Math.max(5, 0.02 * s.size_mb)) {
      await res.body.cancel();
      throw new Error(`IPR sent ${mb.toFixed(0)} MB, its list says ${s.size_mb.toFixed(0)} MB`);
    }
    const { readable, writable } = new FixedLengthStream(length);
    const copy = res.body.pipeTo(writable);
    await env.BUCKET.put(key, readable, { httpMetadata: { contentType: "application/zip" } });
    await copy;
    // a complete ZIP ends with its end-of-central-directory record
    const tail = await env.BUCKET.get(key, { range: { suffix: 22 } });
    const end = tail ? new Uint8Array(await tail.arrayBuffer()) : new Uint8Array();
    if (!(end[0] === 0x50 && end[1] === 0x4b && end[2] === 0x05 && end[3] === 0x06)) throw new Error("the ZIP is incomplete");
    await db.prepare("UPDATE sheets SET mirrored = 1, mirroring_since = NULL, error = NULL, updated = ? WHERE name = ?").bind(now(), s.name).run();
    return { removed: done.length, mirrored: s.name, mb: Math.round(mb), seconds: now() - t };
  } catch (e) {
    await env.BUCKET.delete(key);
    const message = e instanceof Error ? e.message : String(e);
    await db.prepare("UPDATE sheets SET mirroring_since = NULL, error = ?, updated = ? WHERE name = ?").bind(message, now(), s.name).run();
    return { removed: done.length, mirrored: null, sheet: s.name, error: message };
  }
}
