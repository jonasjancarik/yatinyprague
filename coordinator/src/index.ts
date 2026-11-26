// Yet Another Tiny Prague coordinator (pixel-praha): hands out map frames to volunteers' painting clients,
// collects their paintings, and shows progress.

import PAGE from "./page.html";
import MAP_PAGE from "./map.html";
import { adminVerdict, pendingPublications, acknowledgePublications } from "./review";
import { cleanName, isRandomName, lang, MESSAGES, randomName, type Lang } from "./names";
import { renameVolunteer } from "./rename";
import { adminRepaint, clearTiles } from "./repaint";
import { claimGpt, editionFrames, GPT_PX, gptMe, gptOverview, gptParams, isEdition, type Edition, type GptEnv } from "./gpt";
import { adminHint, frameHint, type Hint } from "./hints";
import {
  adminLandmarks, adminReportAction, adminReports, claimCorrection, correctionHeartbeat, correctionOf, correctionsWaiting,
  frameLandmarks, reportConfig, submitReport, uploadCorrectionEmbeds,
} from "./reports";
import REVIEW_PAGE from "./review.html";
import {
  adminRenderVerdict, adminSheets, claimRenderJob, mirrorStep, pendingRenders, renderDone, renderHeartbeat,
  serveRender, serveSheet, uploadRender, type RenderEnv,
} from "./render";
import {
  newsletterCleanup, newsletterConfig, newsletterConfirm, newsletterPage, newsletterSignup, newsletterUnsubscribe,
  privacyPage, checkTurnstile, type NewsEnv,
} from "./newsletter";

export interface Env extends NewsEnv, RenderEnv, GptEnv {
  DB: D1Database;
  BUCKET: R2Bucket;
  ADMIN_TOKEN: string;
  LEASE_SECONDS: string;
  CHECK_RATE: string;
  PIPELINE: string;
  STEPS: string;
  GUIDANCE: string;
  SEED: string;
}

type Volunteer = { id: number; name: string; blocked: number };

const MAX_RESULT_BYTES = 6 * 1024 * 1024;
const CLEANUP_CRON = "17 3 * * *"; // the other trigger mirrors sheets
const REGISTRATIONS_PER_HOUR = 5;
const now = () => Math.floor(Date.now() / 1000);
const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
const err = (status: number, message: string) => json({ error: message }, status);

async function sha256(text: string): Promise<string> {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function bearer(req: Request): string | null {
  const h = req.headers.get("authorization") || "";
  return h.startsWith("Bearer ") ? h.slice(7).trim() : null;
}

async function volunteer(req: Request, env: Env): Promise<Volunteer | null> {
  const token = bearer(req);
  if (!token) return null;
  return env.DB.prepare("SELECT id, name, blocked FROM volunteers WHERE token_hash = ?")
    .bind(await sha256(token)).first<Volunteer>();
}

function isAdmin(req: Request, env: Env): boolean {
  const token = bearer(req);
  return !!env.ADMIN_TOKEN && !!token && token === env.ADMIN_TOKEN;
}

/** What the main map's painters must paint with. A frame with a landmark hint has its own prompt
 * embeddings; every other frame uses the plain prompt's, which the client keeps. */
function paintParams(env: Env, h: Hint) {
  return {
    pipeline: env.PIPELINE, steps: +env.STEPS, guidance: +env.GUIDANCE, seed: +env.SEED,
    hint: h.hint, embeds_url: h.embeds ? `/api/asset/${h.embeds}` : null,
  };
}

// ---------------------------------------------------------------- volunteers

async function claim(req: Request, env: Env, v: Volunteer): Promise<Response> {
  const body = (await req.json().catch(() => ({}))) as { pipeline?: string; edition?: string; corrections?: boolean };
  const t = now();
  const leaseId = crypto.randomUUID();
  const until = t + +env.LEASE_SECONDS;
  if (body.edition === "gpt") {
    // No spot checks here: every repaint costs the painter money, and the model never paints a frame
    // the same way twice. Each painting is still checked against its 3D render.
    if (env.GPT_EDITION !== "open") return err(409, "The GPT version of the map isn't open for painting yet.");
    const f = await claimGpt(env, leaseId, until, t);
    if (!f) return new Response(null, { status: 204 });
    await env.DB.prepare("INSERT INTO leases (id, frame_id, volunteer_id, kind, created, expires, edition) VALUES (?, ?, ?, 'paint', ?, ?, 'gpt')")
      .bind(leaseId, f.id, v.id, t, until).run();
    return json({ lease_id: leaseId, frame_id: f.id, lease_until: until, input_url: `/api/input/${f.id}`,
                  params: await gptParams(env, (await frameHint(env, f.id)).hint) });
  }
  if (body.pipeline !== env.PIPELINE)
    return err(409, `This server paints with "${env.PIPELINE}". Please update your client.`);
  const r = await claimFlux(env, v, leaseId, until, t, !!body.corrections);
  // how many corrections wait for a client with the text encoder (src/reports.ts)
  r.headers.set("x-corrections-waiting", String(await correctionsWaiting(env, t)));
  return r;
}

async function claimFlux(env: Env, v: Volunteer, leaseId: string, until: number, t: number, corrections: boolean): Promise<Response> {
  const job = (f: { id: string }, kind: string, params: object) =>
    json({ lease_id: leaseId, frame_id: f.id, kind, lease_until: until, input_url: `/api/input/${f.id}`, params });

  // A correction someone is waiting for comes first, for clients that can encode its hint.
  if (corrections) {
    const c = await claimCorrection(env, leaseId, until, t);
    if (c) {
      await env.DB.prepare("INSERT INTO leases (id, frame_id, volunteer_id, kind, created, expires) VALUES (?, ?, ?, 'correction', ?, ?)")
        .bind(leaseId, c.frame_id, v.id, t, until).run();
      return job({ id: c.frame_id }, "correction", { ...paintParams(env, { hint: c.hint, embeds: null }), report_id: c.id });
    }
  }

  // Now and then, repaint a frame someone else already finished, to check both.
  if (Math.random() < +env.CHECK_RATE) {
    const f = await env.DB.prepare(
      `SELECT f.id, f.i, f.j, f.hint, f.embeds FROM frames f JOIN results r ON r.id = f.accepted_result
       WHERE f.status = 'accepted' AND r.volunteer_id != ?1 AND r.pipeline = ?2
         AND NOT EXISTS (SELECT 1 FROM results c WHERE c.frame_id = f.id AND c.kind = 'check')
       ORDER BY RANDOM() LIMIT 1`).bind(v.id, env.PIPELINE).first<{ id: string; i: number; j: number } & Hint>();
    if (f) {
      await env.DB.prepare("INSERT INTO leases (id, frame_id, volunteer_id, kind, created, expires) VALUES (?, ?, ?, 'check', ?, ?)")
        .bind(leaseId, f.id, v.id, t, until).run();
      return job(f, "check", paintParams(env, f));
    }
  }

  const f = await env.DB.prepare(
    `UPDATE frames SET status = 'claimed', lease_id = ?1, lease_until = ?2, updated = ?3
     WHERE id = (SELECT id FROM frames
                 WHERE status = 'pending' OR (status = 'claimed' AND lease_until < ?3)
                 ORDER BY priority DESC, j, i LIMIT 1)
     RETURNING id, i, j, hint, embeds`).bind(leaseId, until, t).first<{ id: string; i: number; j: number } & Hint>();
  if (!f) return new Response(null, { status: 204 });
  await env.DB.prepare("INSERT INTO leases (id, frame_id, volunteer_id, kind, created, expires) VALUES (?, ?, ?, 'paint', ?, ?)")
    .bind(leaseId, f.id, v.id, t, until).run();
  return job(f, "paint", paintParams(env, f));
}

async function heartbeat(env: Env, v: Volunteer, leaseId: string): Promise<Response> {
  const until = now() + +env.LEASE_SECONDS;
  const lease = await env.DB.prepare("UPDATE leases SET expires = ? WHERE id = ? AND volunteer_id = ? AND done = 0 RETURNING frame_id, kind, edition")
    .bind(until, leaseId, v.id).first<{ frame_id: string; kind: string; edition: string }>();
  if (!lease) return err(404, "Unknown or finished lease");
  if (lease.kind === "paint") {
    const ok = await (lease.edition === "flux"
      ? env.DB.prepare("UPDATE frames SET lease_until = ? WHERE id = ? AND lease_id = ? AND status = 'claimed' RETURNING id")
        .bind(until, lease.frame_id, leaseId)
      : env.DB.prepare(`UPDATE edition_frames SET lease_until = ? WHERE edition = ? AND frame_id = ? AND lease_id = ? AND status = 'claimed'
                        RETURNING frame_id`).bind(until, lease.edition, lease.frame_id, leaseId)).first();
    if (!ok) return err(409, "This frame was handed to someone else after your claim ran out");
  }
  if (lease.kind === "correction" && !(await correctionHeartbeat(env, leaseId, until)))
    return err(409, "This correction was handed to someone else after your claim ran out");
  return json({ lease_until: until });
}

async function submit(req: Request, env: Env, v: Volunteer, leaseId: string): Promise<Response> {
  const lease = await env.DB.prepare("SELECT frame_id, kind, edition FROM leases WHERE id = ? AND volunteer_id = ? AND done = 0")
    .bind(leaseId, v.id).first<{ frame_id: string; kind: string; edition: string }>();
  if (!lease) return err(404, "Unknown or finished lease");
  const flux = lease.edition === "flux";
  if (lease.kind === "paint") {
    const f = await (flux
      ? env.DB.prepare("SELECT status, lease_id FROM frames WHERE id = ?").bind(lease.frame_id)
      : env.DB.prepare("SELECT status, lease_id FROM edition_frames WHERE edition = ? AND frame_id = ?").bind(lease.edition, lease.frame_id)
    ).first<{ status: string; lease_id: string }>();
    if (!f || f.status !== "claimed" || f.lease_id !== leaseId)
      return err(409, "This frame was handed to someone else after your claim ran out");
  }
  if (lease.kind === "correction") {
    const c = await correctionOf(env, leaseId);
    if (!c) return err(409, "This correction was handed to someone else after your claim ran out");
    if (!c.embeds) return err(409, "Upload the prompt embeddings for this correction first");
  }
  const bytes = new Uint8Array(await req.arrayBuffer());
  const isWebp = bytes.length > 12 && String.fromCharCode(...bytes.slice(0, 4)) === "RIFF" && String.fromCharCode(...bytes.slice(8, 12)) === "WEBP";
  if (!isWebp) return err(400, "Upload the painting as a WebP image");
  if (bytes.length > MAX_RESULT_BYTES) return err(413, "Painting is too large");

  const key = `results/${flux ? "" : lease.edition + "/"}${lease.frame_id}/${leaseId}.webp`;
  await env.BUCKET.put(key, bytes, { httpMetadata: { contentType: "image/webp" } });
  const t = now();
  // what the painter's own API key paid, as their client reported it (a dollar at most per frame)
  const cost = flux ? null : Math.min(Math.max(+(req.headers.get("x-cost") || 0) || 0, 0), 1);
  // the most GPU memory the frame needed on the painter's computer, so the stated requirements rest on real cards
  const peak = +(req.headers.get("x-gpu-peak-gb") || 0);
  const gpuPeak = peak > 0 && peak < 1000 ? peak : null;
  await env.DB.batch([
    env.DB.prepare(`INSERT INTO results (frame_id, lease_id, volunteer_id, kind, r2_key, pipeline, device, seconds, created, edition, cost, gpu_peak_gb)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`)
      .bind(lease.frame_id, leaseId, v.id, lease.kind, key, (req.headers.get("x-pipeline") || "").slice(0, 120),
            (req.headers.get("x-device") || "").slice(0, 80), +(req.headers.get("x-seconds") || 0), t, lease.edition, cost, gpuPeak),
    env.DB.prepare("UPDATE leases SET done = 1 WHERE id = ?").bind(leaseId),
    ...(lease.kind === "paint"
      ? [flux
        ? env.DB.prepare("UPDATE frames SET status = 'submitted', updated = ? WHERE id = ?").bind(t, lease.frame_id)
        : env.DB.prepare("UPDATE edition_frames SET status = 'submitted', updated = ? WHERE edition = ? AND frame_id = ?")
          .bind(t, lease.edition, lease.frame_id)]
      : []),
    // a correction's trial now waits for the automatic check (review.ts)
    ...(lease.kind === "correction"
      ? [env.DB.prepare("UPDATE reports SET status = 'checking', updated = ? WHERE lease_id = ? AND status = 'trying'").bind(t, leaseId)]
      : []),
  ]);
  return json({ ok: true });
}

// --------------------------------------------------------------------- admin

const VIEW_RE = /^h\d+$/;

async function adminFrames(req: Request, env: Env): Promise<Response> {
  const frames = (await req.json()) as { id: string; view: string; i: number; j: number; priority?: number; sheets?: string[] }[];
  const bad = frames.find((f) => !VIEW_RE.test(f.view) || f.id !== `${f.view}_f${f.i}_${f.j}`);
  if (bad) return err(400, `Frame ids must be <view>_f<i>_<j>, got ${JSON.stringify(bad)}`);
  const stmts = frames.map((f) =>
    env.DB.prepare("INSERT INTO frames (id, view, i, j, priority, updated) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET priority = excluded.priority")
      .bind(f.id, f.view, f.i, f.j, f.priority ?? 0, now()));
  // the sheets each frame's render needs, for render jobs and the mirror
  for (const f of frames)
    for (const sheet of f.sheets ?? [])
      stmts.push(env.DB.prepare("INSERT INTO frame_sheets (frame_id, sheet) VALUES (?, ?) ON CONFLICT DO NOTHING").bind(f.id, sheet));
  for (let k = 0; k < stmts.length; k += 100) await env.DB.batch(stmts.slice(k, k + 100));
  return json({ frames: frames.length });
}

async function adminInput(req: Request, env: Env, frameId: string): Promise<Response> {
  const f = await env.DB.prepare("SELECT id FROM frames WHERE id = ?").bind(frameId).first();
  if (!f) return err(404, "Unknown frame; register it first");
  await env.BUCKET.put(`inputs/${frameId}.jpg`, await req.arrayBuffer(), { httpMetadata: { contentType: "image/jpeg" } });
  await env.DB.prepare("UPDATE frames SET status = 'pending', updated = ? WHERE id = ? AND status = 'waiting_input'").bind(now(), frameId).run();
  return json({ ok: true });
}

// ------------------------------------------------------------ public extras

async function createVolunteer(env: Env, wanted: string, l: Lang = "en"): Promise<Response> {
  let name: string;
  if (wanted.trim()) {
    const c = cleanName(wanted, l);
    if (!c.name) return err(400, c.problem!);
    name = c.name;
  } else {
    name = randomName();
    for (let k = 0; k < 5 && (await nameTaken(env, name)); k++) name = randomName();
  }
  if (await nameTaken(env, name)) return err(409, MESSAGES[l].taken(name));
  const token = [...crypto.getRandomValues(new Uint8Array(24))].map((b) => b.toString(16).padStart(2, "0")).join("");
  await env.DB.prepare("INSERT INTO volunteers (name, token_hash, created) VALUES (?, ?, ?)").bind(name, await sha256(token), now()).run();
  return json({ name, token });
}

async function nameTaken(env: Env, name: string): Promise<boolean> {
  return !!(await env.DB.prepare("SELECT 1 FROM volunteers WHERE name = ? COLLATE NOCASE").bind(name).first());
}

async function register(req: Request, env: Env): Promise<Response> {
  const ip = req.headers.get("cf-connecting-ip") || "local";
  const ipHash = await sha256("pixel-praha:" + ip);
  const t = now();
  const recent = await env.DB.prepare("SELECT COUNT(*) AS n FROM registrations WHERE ip_hash = ? AND created > ?")
    .bind(ipHash, t - 3600).first<{ n: number }>();
  const body = (await req.json().catch(() => ({}))) as { name?: string; lang?: string };
  const l = lang(body.lang);
  if ((recent?.n ?? 0) >= REGISTRATIONS_PER_HOUR) return err(429, MESSAGES[l].tooMany);
  const res = await createVolunteer(env, typeof body.name === "string" ? body.name : "", l);
  if (res.ok) await env.DB.prepare("INSERT INTO registrations (ip_hash, created) VALUES (?, ?)").bind(ipHash, t).run();
  return res;
}

async function overview(env: Env): Promise<Response> {
  const t = now();
  const [counts, lastHour, last3h, active, compute, painters, recent, perView] = await env.DB.batch([
    env.DB.prepare(`SELECT COUNT(*) AS total, SUM(status = 'accepted') AS accepted,
                    SUM(status NOT IN ('waiting_input', 'rendered')) AS with_input FROM frames`),
    env.DB.prepare("SELECT COUNT(*) AS n FROM results WHERE edition = 'flux' AND kind = 'paint' AND verdict = 'accepted' AND created > ?").bind(t - 3600),
    env.DB.prepare("SELECT COUNT(*) AS n FROM results WHERE edition = 'flux' AND kind = 'paint' AND verdict = 'accepted' AND created > ?").bind(t - 3 * 3600),
    env.DB.prepare("SELECT COUNT(DISTINCT volunteer_id) AS n FROM leases WHERE edition = 'flux' AND ((done = 0 AND expires > ?1) OR created > ?2)").bind(t, t - 900),
    env.DB.prepare("SELECT COALESCE(SUM(seconds), 0) AS s FROM results WHERE edition = 'flux' AND verdict IN ('accepted', 'match')"),
    env.DB.prepare(
      `SELECT v.name, v.accepted AS frames, MAX(r.created) AS last FROM volunteers v JOIN results r ON r.volunteer_id = v.id AND r.edition = 'flux'
       WHERE v.accepted > 0 AND v.blocked = 0 GROUP BY v.id ORDER BY v.accepted DESC, last DESC LIMIT 20`),
    env.DB.prepare(
      `SELECT r.frame_id, v.name, r.created AS at FROM results r JOIN volunteers v ON v.id = r.volunteer_id
       WHERE r.edition = 'flux' AND r.kind = 'paint' AND r.verdict = 'accepted' ORDER BY r.id DESC LIMIT 12`),
    env.DB.prepare("SELECT view, COUNT(*) AS total, COALESCE(SUM(status = 'accepted'), 0) AS accepted FROM frames GROUP BY view"),
  ]);
  const c = counts.results[0] as { total: number; accepted: number | null; with_input: number | null };
  const accepted = c.accepted ?? 0;
  const rate = (last3h.results[0] as { n: number }).n / 3;
  return json({
    total: c.total,
    accepted,
    with_input: c.with_input ?? 0,
    last_hour: (lastHour.results[0] as { n: number }).n,
    active_painters: (active.results[0] as { n: number }).n,
    eta_hours: rate > 0 ? (c.total - accepted) / rate : null,
    compute_hours: (compute.results[0] as { s: number }).s / 3600,
    painters: painters.results,
    recent: recent.results,
    views: perView.results,
    gpt_open: env.GPT_EDITION === "open",
  });
}

/** A painter's own numbers, for the client's summaries: checked frames, place on the leaderboard. */
async function me(env: Env, v: Volunteer): Promise<Response> {
  const [mine, waiting, ahead, painters] = await env.DB.batch([
    env.DB.prepare("SELECT accepted, rejected, rendered, render_rejected FROM volunteers WHERE id = ?").bind(v.id),
    env.DB.prepare("SELECT COUNT(*) AS n FROM results WHERE volunteer_id = ? AND edition = 'flux' AND verdict IS NULL").bind(v.id),
    env.DB.prepare(
      `SELECT COUNT(*) AS n FROM volunteers WHERE blocked = 0 AND accepted > (SELECT accepted FROM volunteers WHERE id = ?)`).bind(v.id),
    env.DB.prepare("SELECT COUNT(*) AS n FROM volunteers WHERE blocked = 0 AND accepted > 0"),
  ]);
  const m = mine.results[0] as { accepted: number; rejected: number; rendered: number; render_rejected: number };
  const n = (r: D1Result) => (r.results[0] as { n: number }).n;
  return json({
    name: v.name, random_name: isRandomName(v.name), accepted: m.accepted, rejected: m.rejected, waiting: n(waiting),
    rendered: m.rendered, render_rejected: m.render_rejected,
    rank: m.accepted > 0 ? n(ahead) + 1 : null, painters: n(painters),
    ...(await gptMe(env, v.id)),
  });
}

// Painting with OpenAI needs none of the local model's packages, so /paint_gpt.py leaves them out
// and starts in seconds instead of downloading PyTorch.
const GPT_DEPENDENCIES = ["pillow", "requests", "rich>=13", "numpy", "shapely"];

/** The volunteer client, with this server filled in as its default; edition "gpt" for /paint_gpt.py. */
async function clientScript(req: Request, env: Env, edition: Edition = "flux"): Promise<Response> {
  const obj = await env.BUCKET.get("assets/paint_client.py");
  if (!obj) return err(404, "The painting client hasn't been published yet");
  const origin = new URL(req.url).origin;
  let text = (await obj.text()).replace('DEFAULT_SERVER = None', `DEFAULT_SERVER = ${JSON.stringify(origin)}`);
  if (edition === "gpt")
    text = text.replace('DEFAULT_EDITION = "flux"', 'DEFAULT_EDITION = "gpt"')
      .replace(/^# dependencies = \[\n[\s\S]*?^# \]$/m, ["# dependencies = [", ...GPT_DEPENDENCIES.map((d) => `#   "${d}",`), "# ]"].join("\n"));
  return new Response(text, { headers: { "content-type": "text/x-python; charset=utf-8", "cache-control": "no-cache" } });
}

// ----------------------------------------------------------------- zoomable map

const TILE_PX = 768; // base grid step (project.json step_px), also the served tile size
// Both editions paint at twice the grid resolution: each frame owns 2 x 2 tiles (pipeline/tiles.py).
const TILE_SCALE: Record<Edition, number> = { flux: 2, gpt: GPT_PX / 1024 };
// shown where no tile exists yet (nothing painted there)
const EMPTY_PNG = Uint8Array.from(atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="), (c) => c.charCodeAt(0));

/** Size of one view's tile pyramid (matches pipeline/tiles.py) and where painting has happened so far. */
async function mapInfo(env: Env, view: string, edition: Edition): Promise<Response> {
  if (!VIEW_RE.test(view)) return err(400, "Unknown view");
  const all = await env.DB.prepare("SELECT MIN(i) AS i0, MAX(i) AS i1, MIN(j) AS j0, MAX(j) AS j1 FROM frames WHERE view = ?")
    .bind(view).first<{ i0: number; i1: number; j0: number; j1: number }>();
  if (!all || all.i0 === null) return err(404, "No frames in this view yet");
  const done = await (edition === "flux"
    ? env.DB.prepare(
      "SELECT COUNT(*) AS n, MIN(i) AS i0, MAX(i) AS i1, MIN(j) AS j0, MAX(j) AS j1 FROM frames WHERE view = ? AND status = 'accepted'")
      .bind(view)
    : env.DB.prepare(
      `SELECT COUNT(*) AS n, MIN(f.i) AS i0, MAX(f.i) AS i1, MIN(f.j) AS j0, MAX(f.j) AS j1
       FROM frames f JOIN edition_frames e ON e.frame_id = f.id AND e.edition = ? WHERE f.view = ? AND e.status = 'accepted'`)
      .bind(edition, view)).first<{ n: number; i0: number; i1: number; j0: number; j1: number }>();
  // bumped by the reviewer after it uploads tiles, so browsers fetch the new ones
  const version = (await (await env.BUCKET.get("tiles/version"))?.text()) || "0";
  const cols = all.i1 - all.i0 + 1, rows = all.j1 - all.j0 + 1;
  const k = TILE_SCALE[edition], block = TILE_PX * k; // block: the pixels one frame owns on this map
  return json({
    view, edition, tile: TILE_PX, block, cols, rows, origin: { i: all.i0, j: all.j0 }, width: cols * block, height: rows * block,
    levels: Math.max(0, Math.ceil(Math.log2(Math.max(cols, rows) * k))),
    painted: done && done.n ? { frames: done.n, x0: done.i0 - all.i0, x1: done.i1 - all.i0, y0: done.j0 - all.j0, y1: done.j1 - all.j0 } : null,
    version,
  });
}

/** R2 prefix of an edition's map files: tiles/h0/... for the main map, tiles/gpt/h0/... for the GPT one. */
const ed = (edition: string | undefined) => (edition && edition !== "flux" ? edition + "/" : "");

async function serveTile(env: Env, edition: string | undefined, view: string, z: string, x: string, y: string): Promise<Response> {
  const obj = await env.BUCKET.get(`tiles/${ed(edition)}${view}/${z}/${x}_${y}.webp`);
  const cache = "public, max-age=300";
  if (!obj) return new Response(EMPTY_PNG, { headers: { "content-type": "image/png", "cache-control": cache } });
  return new Response(obj.body, { headers: { "content-type": "image/webp", "cache-control": cache } });
}

// --------------------------------------------------------------------- router

async function serveObject(env: Env, key: string, cache = "public, max-age=3600"): Promise<Response> {
  const obj = await env.BUCKET.get(key);
  if (!obj) return err(404, "Not found");
  return new Response(obj.body, { headers: { "content-type": obj.httpMetadata?.contentType || "application/octet-stream", "cache-control": cache } });
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const p = url.pathname;
    const m = req.method;
    let mm0: RegExpMatchArray | null;

    // public
    if (m === "GET" && p === "/") return new Response(PAGE, { headers: { "content-type": "text/html; charset=utf-8" } });
    if (m === "GET" && p === "/api/frames") {
      // ?view=h0 for one view's frames, or every view without it
      // &edition=gpt for the GPT version of the map
      const view = url.searchParams.get("view");
      if (view !== null && !VIEW_RE.test(view)) return err(400, "Unknown view");
      const edition = url.searchParams.get("edition") || "flux";
      if (!isEdition(edition)) return err(400, "Unknown edition");
      return json((await editionFrames(env, edition, view)).results);
    }
    if (m === "GET" && p === "/api/overview")
      return url.searchParams.get("edition") === "gpt" ? json(await gptOverview(env, now())) : overview(env);
    if (m === "GET" && (p === "/map" || p === "/map/")) return new Response(MAP_PAGE, { headers: { "content-type": "text/html; charset=utf-8" } });
    if (m === "GET" && p === "/api/map") {
      const edition = url.searchParams.get("edition") || "flux";
      return isEdition(edition) ? mapInfo(env, url.searchParams.get("view") || "h0", edition) : err(400, "Unknown edition");
    }
    if (m === "GET" && p === "/review") return new Response(REVIEW_PAGE, { headers: { "content-type": "text/html; charset=utf-8" } });
    if (m === "GET" && (mm0 = p.match(/^\/api\/frame-landmarks\/(h\d+_f-?\d+_-?\d+)$/))) return frameLandmarks(env, mm0[1]);
    if (m === "GET" && p === "/api/report") return reportConfig(env);
    if (m === "POST" && p === "/api/report")
      return submitReport(req, env, (token, action) => checkTurnstile(env, token, req, url, action));
    if (m === "GET" && p === "/api/views") return serveObject(env, "map/views.json", "public, max-age=300");
    if (m === "GET" && (mm0 = p.match(/^\/api\/tile\/(?:(gpt)\/)?(h\d+)\/(\d+)\/(\d+)\/(\d+)$/)))
      return serveTile(env, mm0[1], mm0[2], mm0[3], mm0[4], mm0[5]);
    if (m === "POST" && p === "/api/register") return register(req, env);
    if (m === "GET" && p === "/privacy") return privacyPage(req, env, url);
    if (m === "GET" && p === "/api/newsletter") return newsletterConfig(env);
    if (m === "POST" && p === "/api/newsletter") {
      const v = bearer(req) ? await volunteer(req, env) : null;
      return newsletterSignup(req, env, url, !!v && !v.blocked);
    }
    if (m === "GET" && p === "/newsletter/confirm") return newsletterPage(req, env, url, "confirm");
    if (m === "GET" && p === "/newsletter/unsubscribe") return newsletterPage(req, env, url, "unsub");
    if (m === "POST" && p === "/api/newsletter/confirm") return newsletterConfirm(req, env, url);
    if (m === "POST" && p === "/api/newsletter/unsubscribe") return newsletterUnsubscribe(req, env, url);
    if (m === "GET" && p === "/paint_client.py") return clientScript(req, env);
    if (m === "GET" && p === "/paint_gpt.py") return clientScript(req, env, "gpt");
    if (m === "GET" && (mm0 = p.match(/^\/api\/thumb\/(?:(gpt)\/)?([\w-]+)$/)))
      return serveObject(env, `thumbs/${ed(mm0[1])}${mm0[2]}.webp`, "public, max-age=86400");
    let mm = p.match(/^\/api\/painting\/(\d+)$/);
    if (m === "GET" && mm) {
      const r = await env.DB.prepare("SELECT r2_key FROM results WHERE id = ?").bind(+mm[1]).first<{ r2_key: string }>();
      return r ? serveObject(env, r.r2_key, "public, max-age=86400, immutable") : err(404, "Not found");
    }

    // admin
    if (p.startsWith("/admin/")) {
      if (!isAdmin(req, env)) return err(401, "Admin token required");
      if (m === "POST" && p === "/admin/frames") return adminFrames(req, env);
      if (m === "POST" && p === "/admin/sheets") return adminSheets(req, env);
      if (m === "POST" && p === "/admin/mirror-next") return json(await mirrorStep(env));
      if (m === "GET" && p === "/admin/mirror") {
        const { results } = await env.DB.prepare(
          "SELECT mirrored, COUNT(*) AS sheets, ROUND(SUM(size_mb) / 1024, 1) AS gb, MAX(error) AS error FROM sheets GROUP BY mirrored").all();
        return json(results);
      }
      if (m === "GET" && p === "/admin/renders") return pendingRenders(env);
      if ((mm = p.match(/^\/admin\/render\/(\d+)$/)) && m === "GET") return serveRender(env, +mm[1]);
      if ((mm = p.match(/^\/admin\/render-verdict\/(\d+)$/)) && m === "POST") return adminRenderVerdict(req, env, +mm[1]);
      if (m === "POST" && p === "/admin/volunteers") {
        const { name } = (await req.json()) as { name?: string };
        return createVolunteer(env, name || "");
      }
      if (m === "PUT" && p === "/admin/tile-version") {
        await env.BUCKET.put("tiles/version", String(Date.now()));
        return json({ ok: true });
      }
      if ((mm = p.match(/^\/admin\/tile\/(?:(gpt)\/)?(h\d+)\/(\d+)\/(\d+)\/(\d+)$/)) && m === "PUT") {
        await env.BUCKET.put(`tiles/${ed(mm[1])}${mm[2]}/${mm[3]}/${mm[4]}_${mm[5]}.webp`, await req.arrayBuffer(), { httpMetadata: { contentType: "image/webp" } });
        return json({ ok: true });
      }
      // the cameras of the views, so the map can keep its place when it turns (written by admin.py frames)
      if (m === "PUT" && p === "/admin/views") {
        await env.BUCKET.put("map/views.json", await req.arrayBuffer(), { httpMetadata: { contentType: "application/json" } });
        return json({ ok: true });
      }
      if ((mm = p.match(/^\/admin\/thumb\/(?:(gpt)\/)?([\w-]+)$/)) && m === "PUT") {
        await env.BUCKET.put(`thumbs/${ed(mm[1])}${mm[2]}.webp`, await req.arrayBuffer(), { httpMetadata: { contentType: "image/webp" } });
        return json({ ok: true });
      }
      if (p === "/admin/repaint" && (m === "GET" || m === "POST")) return adminRepaint(req, env);
      if (m === "POST" && p === "/admin/clear-tiles") return clearTiles(req, env);
      if (m === "GET" && p === "/admin/publications") return pendingPublications(env);
      if (m === "POST" && p === "/admin/publications/ack") return acknowledgePublications(req, env);
      if (m === "GET" && p === "/admin/submitted") {
        const { results } = await env.DB.prepare(
          `SELECT r.id, r.frame_id, r.kind, r.edition, r.volunteer_id, v.name, r.device, r.seconds, f.accepted_result
           FROM results r JOIN volunteers v ON v.id = r.volunteer_id JOIN frames f ON f.id = r.frame_id
           WHERE r.verdict IS NULL ORDER BY r.id LIMIT 200`).all();
        return json(results);
      }
      if ((mm = p.match(/^\/admin\/input\/([\w-]+)$/)) && m === "PUT") return adminInput(req, env, mm[1]);
      if ((mm = p.match(/^\/admin\/asset\/([\w.-]+)$/)) && m === "PUT") {
        await env.BUCKET.put(`assets/${mm[1]}`, await req.arrayBuffer());
        return json({ ok: true });
      }
      if ((mm = p.match(/^\/admin\/verdict\/(\d+)$/)) && m === "POST") return adminVerdict(req, env, +mm[1]);
      if ((mm = p.match(/^\/admin\/hint\/([\w-]+)$/)) && m === "PUT") return adminHint(req, env, mm[1]);
      if (m === "GET" && p === "/admin/reports")
        return adminReports(env, url.searchParams.get("status")?.split(",").filter(Boolean) ?? null);
      if ((mm = p.match(/^\/admin\/report\/(\d+)$/)) && m === "POST") return adminReportAction(req, env, +mm[1]);
      if (m === "POST" && p === "/admin/landmarks") return adminLandmarks(req, env);
      if ((mm = p.match(/^\/admin\/input\/([\w-]+)$/)) && m === "GET") return serveObject(env, `inputs/${mm[1]}.jpg`, "no-store");
      return err(404, "Not found");
    }

    // volunteers
    if (p.startsWith("/api/")) {
      const v = await volunteer(req, env);
      if (!v) return err(401, "Volunteer token required");
      if (v.blocked) return err(403, "This token has been paused because several paintings failed the checks");
      if (m === "POST" && p === "/api/claim") return claim(req, env, v);
      if ((mm = p.match(/^\/api\/heartbeat\/([\w-]+)$/)) && m === "POST") return heartbeat(env, v, mm[1]);
      if ((mm = p.match(/^\/api\/result\/([\w-]+)$/)) && m === "PUT") return submit(req, env, v, mm[1]);
      if ((mm = p.match(/^\/api\/input\/([\w-]+)$/)) && m === "GET") return serveObject(env, `inputs/${mm[1]}.jpg`);
      if ((mm = p.match(/^\/api\/asset\/([\w.-]+)$/)) && m === "GET") return serveObject(env, `assets/${mm[1]}`);
      if ((mm = p.match(/^\/api\/correction\/([\w-]+)\/embeds$/)) && m === "PUT") {
        const lease = await env.DB.prepare("SELECT 1 FROM leases WHERE id = ? AND volunteer_id = ? AND kind = 'correction' AND done = 0")
          .bind(mm[1], v.id).first();
        return lease ? uploadCorrectionEmbeds(req, env, mm[1]) : err(404, "Unknown or finished lease");
      }
      if (m === "GET" && p === "/api/me") return me(env, v);
      if (m === "POST" && p === "/api/render/claim") return claimRenderJob(req, env, v.id);
      if ((mm = p.match(/^\/api\/render\/([\w-]+)\/heartbeat$/)) && m === "POST") return renderHeartbeat(env, v.id, mm[1]);
      if ((mm = p.match(/^\/api\/render\/([\w-]+)\/done$/)) && m === "POST") return renderDone(env, v.id, mm[1]);
      if ((mm = p.match(/^\/api\/render\/([\w-]+)\/(h\d+_f-?\d+_-?\d+)$/)) && m === "PUT") return uploadRender(req, env, v.id, mm[1], mm[2]);
      if ((mm = p.match(/^\/api\/sheet\/(\d+-\d+)$/)) && m === "GET") return serveSheet(req, env, mm[1]);
      if (m === "POST" && p === "/api/me/name") {
        const body = (await req.json().catch(() => ({}))) as { name?: unknown; lang?: string };
        const r = await renameVolunteer(env.DB, v.id, body.name, lang(body.lang), now());
        return json(r.body, r.status);
      }
    }
    return err(404, "Not found");
  },

  // wrangler.jsonc triggers: every 5 minutes, mirror the next 3D model sheet; once a day, forget
  // unconfirmed sign-ups and old rate-limit records
  async scheduled(event: ScheduledController, env: Env): Promise<void> {
    if (event.cron !== CLEANUP_CRON) {
      console.log("mirror", JSON.stringify(await mirrorStep(env)));
      return;
    }
    await env.DB.prepare("DELETE FROM registrations WHERE created < ?").bind(now() - 86400).run();
    // reports keep a hashed IP address only for a day, for the rate limit
    await env.DB.prepare("UPDATE reports SET ip_hash = NULL WHERE ip_hash IS NOT NULL AND created < ?").bind(now() - 86400).run();
    await newsletterCleanup(env);
  },
} satisfies ExportedHandler<Env>;
