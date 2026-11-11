// Corrections: visitors report a mistake on the map (a statue "painted" as a tree), the organiser
// writes a landmark hint for it on the review page (/review) or with admin.py, a volunteer's client
// encodes the hint and "paints" a trial of that frame, the automatic check looks at the trial, and
// the organiser either puts it on the map or keeps the old painting. Nothing reaches the map without
// that last click. The states of a report are listed with its table in schema.sql.

export interface ReportsEnv {
  DB: D1Database;
  BUCKET: R2Bucket;
  TURNSTILE_SECRET?: string;
  TURNSTILE_SITEKEY?: string;
}

const now = () => Math.floor(Date.now() / 1000);
const json = (data: unknown, status = 200) => Response.json(data, { status });

export const REPORTS_PER_DAY = 10; // from one IP address
const NOTE_MAX = 300;
const EMBEDS_MIN = 1_000_000, EMBEDS_MAX = 12_000_000; // one prompt's embeddings are about 7.9 MB

type Turnstile = (token: unknown, action: string) => Promise<boolean>;

/** Words for a place in the frame (0-1 from the left and top), as pipeline/landmarks.py writes them. */
export function where(px: number, py: number): string {
  const band = (v: number, w: [string, string, string, string]) =>
    v < 0.3 ? w[0] : v < 0.43 ? w[1] : v <= 0.57 ? null : v <= 0.7 ? w[2] : w[3];
  const col = band(px, ["left", "a little left of the centre", "a little right of the centre", "right"]);
  const row = band(py, ["top", "a little above the centre", "a little below the centre", "bottom"]);
  if ((row === "top" || row === "bottom") && (col === "left" || col === "right")) return `${row} ${col}`;
  return [row, col].filter(Boolean).join(", ") || "in the centre";
}

/** A first draft of the hint, for the organiser to check and edit. */
export function suggestHint(r: { x: number; y: number; note: string; descr?: string | null; place?: string | null }): string {
  if (r.descr) return `Landmarks, not trees or other objects: ${r.descr}, ${r.place || where(r.x, r.y)}.`;
  const what = r.note.trim().replace(/[.\s]+$/, "") || "the landmark the 3D render shows";
  return `Landmarks: ${what}, ${where(r.x, r.y)}.`;
}

async function hashIp(req: Request): Promise<string> {
  const ip = req.headers.get("cf-connecting-ip") || "local";
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode("pixel-praha-report:" + ip));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// ------------------------------------------------------------------ visitors

/** GET /api/frame-landmarks/<frame>: what OpenStreetMap has in a frame, for the report form. */
export async function frameLandmarks(env: ReportsEnv, frameId: string): Promise<Response> {
  const { results } = await env.DB.prepare(
    "SELECT osm_id, name, descr, px, py, place FROM frame_landmarks WHERE frame_id = ? ORDER BY osm_id").bind(frameId).all();
  return new Response(JSON.stringify(results), { headers: { "content-type": "application/json", "cache-control": "public, max-age=3600" } });
}

/** GET /api/report: whether the form needs a Turnstile check, and its site key. */
export function reportConfig(env: ReportsEnv): Response {
  return json({ turnstile_sitekey: env.TURNSTILE_SECRET && env.TURNSTILE_SITEKEY ? env.TURNSTILE_SITEKEY : null });
}

/** POST /api/report {frame, x, y, landmark?, note, lang?, turnstile?, website?}. Answers {ok} or
 * {error: code}; the map shows the words for each code. */
export async function submitReport(req: Request, env: ReportsEnv, turnstile: Turnstile): Promise<Response> {
  const b = (await req.json().catch(() => ({}))) as Record<string, unknown>;
  if (b.website) return json({ ok: true }); // the hidden field only robots fill in
  const frame = typeof b.frame === "string" ? b.frame : "";
  const x = Number(b.x), y = Number(b.y);
  const note = typeof b.note === "string" ? b.note.trim().slice(0, NOTE_MAX) : "";
  const landmark = typeof b.landmark === "string" && b.landmark ? b.landmark : null;
  if (!/^h\d+_f-?\d+_-?\d+$/.test(frame) || !(x >= 0 && x <= 1 && y >= 0 && y <= 1) || (!note && !landmark))
    return json({ error: "incomplete" }, 400);
  const f = await env.DB.prepare("SELECT status, accepted_result FROM frames WHERE id = ?").bind(frame)
    .first<{ status: string; accepted_result: number | null }>();
  if (!f || !f.accepted_result) return json({ error: "not_painted" }, 400);
  if (landmark && !(await env.DB.prepare("SELECT 1 FROM frame_landmarks WHERE frame_id = ? AND osm_id = ?").bind(frame, landmark).first()))
    return json({ error: "incomplete" }, 400);
  const ipHash = await hashIp(req), t = now();
  const recent = await env.DB.prepare("SELECT COUNT(*) AS n FROM reports WHERE ip_hash = ? AND created > ?")
    .bind(ipHash, t - 86400).first<{ n: number }>();
  if ((recent?.n ?? 0) >= REPORTS_PER_DAY) return json({ error: "too_many" }, 429);
  if (env.TURNSTILE_SECRET && env.TURNSTILE_SITEKEY && !(await turnstile(b.turnstile, "report")))
    return json({ error: "verify" }, 400);
  await env.DB.prepare(
    `INSERT INTO reports (frame_id, x, y, landmark, note, painting, lang, ip_hash, created, updated)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).bind(frame, x, y, landmark, note, f.accepted_result,
    b.lang === "cs" ? "cs" : "en", ipHash, t, t).run();
  return json({ ok: true });
}

// ------------------------------------------------------------------ organiser

/** GET /admin/reports[?status=open,review]: reports with what the review page needs to show them.
 * Without a status: everything that still needs something (not done or dismissed). */
export async function adminReports(env: ReportsEnv, statuses: string[] | null): Promise<Response> {
  const list = statuses?.length ? statuses : ["open", "waiting", "trying", "checking", "review"];
  const { results } = await env.DB.prepare(
    `SELECT r.id, r.frame_id, r.x, r.y, r.landmark, r.note, r.painting, r.lang, r.created, r.status, r.hint,
            r.embeds, r.trial_result, r.updated, f.accepted_result AS current_painting,
            l.name AS landmark_name, l.descr, l.place, l.px, l.py
     FROM reports r JOIN frames f ON f.id = r.frame_id
     LEFT JOIN frame_landmarks l ON l.frame_id = r.frame_id AND l.osm_id = r.landmark
     WHERE r.status IN (SELECT value FROM json_each(?)) ORDER BY r.id`).bind(JSON.stringify(list)).all<Record<string, unknown>>();
  return json(results.map((r) => ({ ...r, suggested_hint: suggestHint(r as never) })));
}

/** POST /admin/report/<id> {action, hint?}:
 *  try (with hint): hand it to the next volunteer's client to encode and "paint" a trial; also to retry
 *  use: put the checked trial on the map, and keep the hint for that frame from now on
 *  keep / dismiss: close it, leaving the map as it is */
export async function adminReportAction(req: Request, env: ReportsEnv, id: number): Promise<Response> {
  const { action, hint } = (await req.json().catch(() => ({}))) as { action?: string; hint?: string };
  const r = await env.DB.prepare("SELECT frame_id, status, embeds, trial_result, hint FROM reports WHERE id = ?").bind(id)
    .first<{ frame_id: string; status: string; embeds: string | null; trial_result: number | null; hint: string | null }>();
  if (!r) return json({ error: "Unknown report" }, 404);
  const t = now();
  if (action === "try") {
    const text = (hint || "").trim();
    if (!text || text.length > 400) return json({ error: "Write the hint first (at most 400 characters)" }, 400);
    if (r.status === "trying" || r.status === "checking")
      return json({ error: "A trial of this report is being made right now; try again once it's done" }, 409);
    await env.DB.prepare(`UPDATE reports SET status = 'waiting', hint = ?, embeds = NULL, trial_result = NULL, lease_id = NULL,
                          lease_until = NULL, updated = ? WHERE id = ?`).bind(text, t, id).run();
    return json({ ok: true, status: "waiting" });
  }
  if (action === "use") {
    if (r.status !== "review" || !r.trial_result || !r.embeds) return json({ error: "This report has no checked trial to use" }, 409);
    // the frame takes the trial as its painting, and its hint from now on, so later spot checks repaint
    // it the same way; map_publications makes the reviewer redraw the map's tiles
    await env.DB.batch([
      env.DB.prepare("UPDATE frames SET hint = ?, embeds = ?, accepted_result = ?, updated = ? WHERE id = ? AND status = 'accepted'")
        .bind(r.hint, r.embeds, r.trial_result, t, r.frame_id),
      env.DB.prepare(`INSERT INTO map_publications (frame_id, result_id, created)
                      SELECT ?1, ?2, ?3 WHERE EXISTS (SELECT 1 FROM frames WHERE id = ?1 AND accepted_result = ?2)
                      ON CONFLICT(frame_id) DO UPDATE SET result_id = excluded.result_id, created = excluded.created`)
        .bind(r.frame_id, r.trial_result, t),
      env.DB.prepare(`UPDATE reports SET status = 'done', updated = ? WHERE id = ?
                      AND EXISTS (SELECT 1 FROM frames WHERE id = ? AND accepted_result = ?)`).bind(t, id, r.frame_id, r.trial_result),
    ]);
    const done = await env.DB.prepare("SELECT status FROM reports WHERE id = ?").bind(id).first<{ status: string }>();
    return done?.status === "done" ? json({ ok: true, status: "done" })
      : json({ error: "The frame isn't on the map right now (it may be being repainted); try again later" }, 409);
  }
  if (action === "keep" || action === "dismiss") {
    if (r.status === "trying" || r.status === "checking")
      return json({ error: "A trial of this report is being made right now; try again once it's done" }, 409);
    await env.DB.prepare("UPDATE reports SET status = 'dismissed', lease_id = NULL, lease_until = NULL, updated = ? WHERE id = ?")
      .bind(t, id).run();
    return json({ ok: true, status: "dismissed" });
  }
  return json({ error: "action must be try, use, keep or dismiss" }, 400);
}

/** POST /admin/landmarks {rows, replace?}: the landmarks of every frame (admin.py landmarks); replace
 * clears the old ones first, so send it with the first batch only. */
export async function adminLandmarks(req: Request, env: ReportsEnv): Promise<Response> {
  const { rows, replace } = (await req.json()) as {
    rows: { frame_id: string; osm_id: string; name: string; descr: string; px: number; py: number; place: string }[]; replace?: boolean;
  };
  const stmts = rows.map((l) => env.DB.prepare(
    `INSERT INTO frame_landmarks (frame_id, osm_id, name, descr, px, py, place) VALUES (?, ?, ?, ?, ?, ?, ?)
     ON CONFLICT (frame_id, osm_id) DO UPDATE SET name = excluded.name, descr = excluded.descr, px = excluded.px,
       py = excluded.py, place = excluded.place`).bind(l.frame_id, l.osm_id, l.name, l.descr, l.px, l.py, l.place));
  if (replace) stmts.unshift(env.DB.prepare("DELETE FROM frame_landmarks"));
  for (let k = 0; k < stmts.length; k += 100) await env.DB.batch(stmts.slice(k, k + 100));
  return json({ ok: true, rows: rows.length });
}

// ------------------------------------------------------------------ volunteers' clients

/** How many corrections wait for a client that can encode hints; sent with every claim, so clients
 * without the text encoder know when downloading it is worth it. */
export async function correctionsWaiting(env: ReportsEnv, t: number): Promise<number> {
  const r = await env.DB.prepare("SELECT COUNT(*) AS n FROM reports WHERE status = 'waiting' OR (status = 'trying' AND lease_until < ?)")
    .bind(t).first<{ n: number }>();
  return r?.n ?? 0;
}

/** Hand the oldest waiting correction to a client that has the text encoder. One statement, so two
 * clients can't get the same one. */
export async function claimCorrection(env: ReportsEnv, leaseId: string, until: number, t: number) {
  return env.DB.prepare(
    `UPDATE reports SET status = 'trying', lease_id = ?1, lease_until = ?2, embeds = NULL, updated = ?3
     WHERE id = (SELECT id FROM reports WHERE status = 'waiting' OR (status = 'trying' AND lease_until < ?3) ORDER BY id LIMIT 1)
     RETURNING id, frame_id, hint`).bind(leaseId, until, t).first<{ id: number; frame_id: string; hint: string }>();
}

/** Keep a correction's claim alive; false when it ran out and went to someone else. */
export async function correctionHeartbeat(env: ReportsEnv, leaseId: string, until: number): Promise<boolean> {
  return !!(await env.DB.prepare("UPDATE reports SET lease_until = ? WHERE lease_id = ? AND status = 'trying' RETURNING id")
    .bind(until, leaseId).first());
}

/** The report a correction lease is for, while it is still that lease's to finish. */
export async function correctionOf(env: ReportsEnv, leaseId: string) {
  return env.DB.prepare("SELECT id, embeds FROM reports WHERE lease_id = ? AND status = 'trying'").bind(leaseId)
    .first<{ id: number; embeds: string | null }>();
}

/** Is this a prompt-embeddings file of the right shape? (safetensors: 8-byte header length, JSON header) */
export function looksLikeEmbeds(bytes: Uint8Array): boolean {
  if (bytes.length < EMBEDS_MIN || bytes.length > EMBEDS_MAX) return false;
  const n = Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true));
  if (n <= 0 || n > 100_000 || 8 + n > bytes.length) return false;
  try {
    const head = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))) as Record<string, { dtype?: string; shape?: number[] }>;
    const t = head.prompt_embeds;
    return !!t && t.dtype === "BF16" && JSON.stringify(t.shape) === "[1,512,7680]" && 8 + n + 2 * 512 * 7680 === bytes.length;
  } catch {
    return false;
  }
}

/** PUT /api/correction/<lease>/embeds: the prompt embeddings the client made from the hint, uploaded
 * before its trial painting. Stored as an asset named after its contents. */
export async function uploadCorrectionEmbeds(req: Request, env: ReportsEnv, leaseId: string): Promise<Response> {
  const r = await correctionOf(env, leaseId);
  if (!r) return json({ error: "This correction was handed to someone else after your claim ran out" }, 409);
  const bytes = new Uint8Array(await req.arrayBuffer());
  if (!looksLikeEmbeds(bytes)) return json({ error: "That isn't a prompt embeddings file this map uses" }, 400);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const name = "embeds-" + [...digest.slice(0, 8)].map((b) => b.toString(16).padStart(2, "0")).join("") + ".safetensors";
  await env.BUCKET.put(`assets/${name}`, bytes);
  await env.DB.prepare("UPDATE reports SET embeds = ?, updated = ? WHERE id = ? AND lease_id = ?").bind(name, now(), r.id, leaseId).run();
  return json({ ok: true, embeds: name });
}
