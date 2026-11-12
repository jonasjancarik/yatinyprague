// The GPT edition: a second map of the same frames, painted with OpenAI's image model on volunteers'
// own API keys, so its cost is split between them. It shares frames, 3D renders, volunteers and
// leases with the main (FLUX) map; each frame's state in this edition is kept in edition_frames.
// The keys never reach this server: the client sends the render to OpenAI itself and uploads
// the painting here, together with what it says the painting cost.

export const EDITIONS = ["flux", "gpt"] as const;
export type Edition = (typeof EDITIONS)[number];
export const isEdition = (e: unknown): e is Edition => typeof e === "string" && (EDITIONS as readonly string[]).includes(e);

export interface GptEnv {
  DB: D1Database;
  BUCKET: R2Bucket;
  GPT_EDITION: string; // "open" lets volunteers paint it; anything else keeps it closed
  GPT_MODEL: string;
  GPT_OPTIONS: string; // JSON: further form fields for OpenAI's images/edits (quality, complexity, ...)
  GPT_PROMPT: string;
  GPT_PRICES: string; // JSON: US dollars per million tokens, for the client's cost estimate and budget
}

export const STYLE_ASSET = "gpt_style.webp"; // optional style reference sent with every frame (admin.py asset)
// Painters pay for every attempt, and the model's mistakes aren't theirs, so rejections pause a
// painter's key only after many more of them than on the main map.
export const GPT_BLOCK_AFTER = 10;
// GPT paintings are twice the main map's 1024 px frames, painted from the full 2048 px render, so
// its map has one more zoom level (TILE_SCALE in index.ts, pipeline/tiles.py)
export const GPT_PX = 2048;

/** What every painter's client must send to OpenAI, so all frames of the edition look alike. A frame
 * with a landmark hint (admin.py hint) has it added to the prompt. */
export async function gptParams(env: GptEnv, hint: string | null = null) {
  const style = await env.BUCKET.head(`assets/${STYLE_ASSET}`);
  return {
    edition: "gpt", api: "images/edits", model: env.GPT_MODEL, options: { size: `${GPT_PX}x${GPT_PX}`, ...JSON.parse(env.GPT_OPTIONS) },
    prompt: hint ? `${env.GPT_PROMPT} ${hint}` : env.GPT_PROMPT, style_url: style ? `/api/asset/${STYLE_ASSET}?v=${style.etag}` : null,
    prices: JSON.parse(env.GPT_PRICES),
  };
}

/** Hand out the highest-priority frame that has a checked 3D render and no GPT painting yet. */
export async function claimGpt(env: GptEnv, leaseId: string, until: number, t: number) {
  // One statement, so two painters can't get the same frame (D1 runs statements one at a time).
  return env.DB.prepare(
    `INSERT INTO edition_frames (edition, frame_id, status, lease_id, lease_until, updated)
     SELECT 'gpt', f.id, 'claimed', ?1, ?2, ?3 FROM frames f
     LEFT JOIN edition_frames e ON e.edition = 'gpt' AND e.frame_id = f.id
     WHERE f.status IN ('pending', 'claimed', 'submitted', 'accepted')
       AND (e.status IS NULL OR e.status = 'pending' OR (e.status = 'claimed' AND e.lease_until < ?3))
     ORDER BY f.priority DESC, f.j, f.i LIMIT 1
     ON CONFLICT (edition, frame_id) DO UPDATE SET
       status = 'claimed', lease_id = excluded.lease_id, lease_until = excluded.lease_until, updated = excluded.updated
     RETURNING frame_id AS id`).bind(leaseId, until, t).first<{ id: string }>();
}

/** One edition's frames, for the map and the reviewer's tiles: same rows as the main map's /api/frames.
 *  pipeline (what painted the accepted painting) picks its water colour in pipeline/water.py. */
export async function editionFrames(env: GptEnv, edition: Edition, view: string | null) {
  if (edition === "flux")
    return env.DB.prepare(
      `SELECT f.id, f.view, f.i, f.j, f.status, f.accepted_result AS r, v.name AS painter, r.pipeline
       FROM frames f LEFT JOIN results r ON r.id = f.accepted_result LEFT JOIN volunteers v ON v.id = r.volunteer_id
       WHERE ?1 IS NULL OR f.view = ?1`).bind(view).all();
  return env.DB.prepare(
    `SELECT f.id, f.view, f.i, f.j,
            CASE WHEN f.status IN ('waiting_input', 'rendered') THEN f.status ELSE COALESCE(e.status, 'pending') END AS status,
            e.accepted_result AS r, v.name AS painter, r.pipeline
     FROM frames f LEFT JOIN edition_frames e ON e.edition = ?2 AND e.frame_id = f.id
     LEFT JOIN results r ON r.id = e.accepted_result LEFT JOIN volunteers v ON v.id = r.volunteer_id
     WHERE ?1 IS NULL OR f.view = ?1`).bind(view, edition).all();
}

/** Progress of the GPT edition, in the same shape as the main map's /api/overview. */
export async function gptOverview(env: GptEnv, t: number) {
  const [counts, lastHour, last3h, active, spent, painters, recent, perView] = await env.DB.batch([
    env.DB.prepare(
      `SELECT COUNT(*) AS total, SUM(e.status = 'accepted') AS accepted,
              SUM(f.status NOT IN ('waiting_input', 'rendered')) AS with_input
       FROM frames f LEFT JOIN edition_frames e ON e.edition = 'gpt' AND e.frame_id = f.id`),
    env.DB.prepare("SELECT COUNT(*) AS n FROM results WHERE edition = 'gpt' AND verdict = 'accepted' AND created > ?").bind(t - 3600),
    env.DB.prepare("SELECT COUNT(*) AS n FROM results WHERE edition = 'gpt' AND verdict = 'accepted' AND created > ?").bind(t - 3 * 3600),
    env.DB.prepare("SELECT COUNT(DISTINCT volunteer_id) AS n FROM leases WHERE edition = 'gpt' AND ((done = 0 AND expires > ?1) OR created > ?2)")
      .bind(t, t - 900),
    // every attempt counts, rejected ones too: the painters paid for them
    env.DB.prepare("SELECT COALESCE(SUM(cost), 0) AS usd, COUNT(*) AS attempts FROM results WHERE edition = 'gpt'"),
    env.DB.prepare(
      `SELECT v.name, COUNT(*) AS frames, MAX(r.created) AS last, ROUND(COALESCE(SUM(r.cost), 0), 2) AS usd
       FROM results r JOIN volunteers v ON v.id = r.volunteer_id
       WHERE r.edition = 'gpt' AND r.verdict = 'accepted' AND v.blocked = 0
       GROUP BY v.id ORDER BY frames DESC, last DESC LIMIT 20`),
    env.DB.prepare(
      `SELECT r.frame_id, v.name, r.created AS at, r.id AS r FROM results r JOIN volunteers v ON v.id = r.volunteer_id
       WHERE r.edition = 'gpt' AND r.verdict = 'accepted' ORDER BY r.id DESC LIMIT 12`),
    env.DB.prepare(
      `SELECT f.view, COUNT(*) AS total, COALESCE(SUM(e.status = 'accepted'), 0) AS accepted
       FROM frames f LEFT JOIN edition_frames e ON e.edition = 'gpt' AND e.frame_id = f.id GROUP BY f.view`),
  ]);
  const c = counts.results[0] as { total: number; accepted: number | null; with_input: number | null };
  const accepted = c.accepted ?? 0;
  const rate = (last3h.results[0] as { n: number }).n / 3;
  const s = spent.results[0] as { usd: number; attempts: number };
  return {
    edition: "gpt", open: env.GPT_EDITION === "open",
    total: c.total, accepted, with_input: c.with_input ?? 0,
    last_hour: (lastHour.results[0] as { n: number }).n,
    active_painters: (active.results[0] as { n: number }).n,
    eta_hours: rate > 0 ? (c.total - accepted) / rate : null,
    spent_usd: s.usd, attempts: s.attempts,
    usd_per_frame: accepted ? s.usd / accepted : null,
    painters: painters.results, recent: recent.results, views: perView.results,
  };
}

/** A painter's own numbers in the GPT edition, for the client. */
export async function gptMe(env: GptEnv, volunteerId: number) {
  const row = await env.DB.prepare(
    `SELECT COALESCE(SUM(verdict = 'accepted'), 0) AS accepted, COALESCE(SUM(verdict = 'rejected'), 0) AS rejected,
            COALESCE(SUM(verdict IS NULL), 0) AS waiting, ROUND(COALESCE(SUM(cost), 0), 4) AS usd
     FROM results WHERE edition = 'gpt' AND volunteer_id = ?`).bind(volunteerId)
    .first<{ accepted: number; rejected: number; waiting: number; usd: number }>();
  return { gpt_accepted: row?.accepted ?? 0, gpt_rejected: row?.rejected ?? 0, gpt_waiting: row?.waiting ?? 0, gpt_usd: row?.usd ?? 0 };
}
