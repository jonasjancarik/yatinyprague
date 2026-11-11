import type { Env } from "./index";
import { GPT_BLOCK_AFTER, isEdition } from "./gpt.ts"; // with the extension, so node --test can load it too

const json = (data: unknown, status = 200) => Response.json(data, { status });

export async function adminVerdict(req: Request, env: Env, resultId: number): Promise<Response> {
  const { verdict, scores } = (await req.json()) as { verdict: string; scores?: unknown };
  const r = await env.DB.prepare("SELECT frame_id, volunteer_id, kind, verdict, edition FROM results WHERE id = ?")
    .bind(resultId).first<{ frame_id: string; volunteer_id: number; kind: string; verdict: string | null; edition: string }>();
  if (!r) return json({ error: "Unknown result" }, 404);
  if (r.edition !== "flux") return editionVerdict(env, resultId, r, verdict, scores);
  const allowed = r.kind === "paint" || r.kind === "correction" ? ["accepted", "rejected"] : ["match", "mismatch"];
  if (!allowed.includes(verdict)) return json({ error: `Verdict must be one of ${allowed.join(", ")}` }, 400);
  if (r.verdict !== null)
    return r.verdict === verdict ? json({ ok: true }) : json({ error: "This result already has a different verdict" }, 409);

  const t = Math.floor(Date.now() / 1000);
  const good = verdict === "accepted" || verdict === "match";
  // D1 batches are transactions. Every side effect is guarded by the still-unreviewed
  // result; write its verdict last so concurrent requests and lost-response retries
  // cannot count a volunteer twice or repeat a frame transition.
  const unreviewed = "EXISTS (SELECT 1 FROM results WHERE id = ? AND verdict IS NULL)";
  // a correction's trial that passes isn't on the map yet (the organiser decides), so it doesn't count
  const stmts = r.kind === "correction" && good ? [] : [env.DB.prepare(
    `UPDATE volunteers SET ${good ? "accepted = accepted + 1" : "rejected = rejected + 1"} WHERE id = ? AND ${unreviewed}`,
  ).bind(r.volunteer_id, resultId)];
  if (r.kind === "paint") {
    stmts.push(verdict === "accepted"
      ? env.DB.prepare(`UPDATE frames SET status = 'accepted', accepted_result = ?, updated = ? WHERE id = ? AND ${unreviewed}`)
        .bind(resultId, t, r.frame_id, resultId)
      : env.DB.prepare(`UPDATE frames SET status = 'pending', lease_id = NULL, lease_until = NULL, updated = ? WHERE id = ? AND ${unreviewed}`)
        .bind(t, r.frame_id, resultId));
    if (verdict === "accepted") stmts.push(env.DB.prepare(
      `INSERT INTO map_publications (frame_id, result_id, created)
       SELECT ?, ?, ? WHERE ${unreviewed}
       ON CONFLICT(frame_id) DO UPDATE SET result_id = excluded.result_id, created = excluded.created`,
    ).bind(r.frame_id, resultId, t, resultId));
  }
  if (r.kind === "correction") {
    // A correction's trial painting (src/reports.ts): once it passes, the organiser compares it with the
    // old painting; if it fails, the correction goes back to wait for another volunteer, who encodes
    // the hint afresh.
    stmts.push(verdict === "accepted"
      ? env.DB.prepare(`UPDATE reports SET status = 'review', trial_result = ?, lease_id = NULL, lease_until = NULL, updated = ?
                        WHERE lease_id = (SELECT lease_id FROM results WHERE id = ?) AND status = 'checking' AND ${unreviewed}`)
        .bind(resultId, t, resultId, resultId)
      : env.DB.prepare(`UPDATE reports SET status = 'waiting', embeds = NULL, lease_id = NULL, lease_until = NULL, updated = ?
                        WHERE lease_id = (SELECT lease_id FROM results WHERE id = ?) AND status = 'checking' AND ${unreviewed}`)
        .bind(t, resultId, resultId));
  }
  stmts.push(
    env.DB.prepare(`UPDATE volunteers SET blocked = 1 WHERE id = ? AND rejected >= 3 AND rejected > accepted / 5 AND ${unreviewed}`)
      .bind(r.volunteer_id, resultId),
    env.DB.prepare("UPDATE results SET verdict = ?, scores = ? WHERE id = ? AND verdict IS NULL")
      .bind(verdict, JSON.stringify(scores ?? null), resultId),
    env.DB.prepare("SELECT verdict FROM results WHERE id = ?").bind(resultId),
  );
  const applied = await env.DB.batch<{ verdict: string }>(stmts);
  return applied[applied.length - 1].results[0].verdict === verdict
    ? json({ ok: true }) : json({ error: "This result already has a different verdict" }, 409);
}

/** A verdict on a painting for another edition's map. Its frame state lives in edition_frames, and it
 * doesn't count towards the main map's leaderboard. Guarded like adminVerdict, verdict written last. */
async function editionVerdict(env: Env, resultId: number, r: { frame_id: string; volunteer_id: number; kind: string; verdict: string | null; edition: string },
                              verdict: string, scores: unknown): Promise<Response> {
  if (r.kind !== "paint" || !["accepted", "rejected"].includes(verdict))
    return json({ error: "Verdict must be one of accepted, rejected" }, 400);
  if (r.verdict !== null)
    return r.verdict === verdict ? json({ ok: true }) : json({ error: "This result already has a different verdict" }, 409);
  const t = Math.floor(Date.now() / 1000);
  const unreviewed = "EXISTS (SELECT 1 FROM results WHERE id = ? AND verdict IS NULL)";
  const stmts = verdict === "accepted"
    ? [
      env.DB.prepare(`UPDATE edition_frames SET status = 'accepted', accepted_result = ?, updated = ? WHERE edition = ? AND frame_id = ? AND ${unreviewed}`)
        .bind(resultId, t, r.edition, r.frame_id, resultId),
      env.DB.prepare(
        `INSERT INTO edition_publications (edition, frame_id, result_id, created) SELECT ?, ?, ?, ? WHERE ${unreviewed}
         ON CONFLICT (edition, frame_id) DO UPDATE SET result_id = excluded.result_id, created = excluded.created`,
      ).bind(r.edition, r.frame_id, resultId, t, resultId),
    ]
    : [
      env.DB.prepare(`UPDATE edition_frames SET status = 'pending', lease_id = NULL, lease_until = NULL, updated = ?
                      WHERE edition = ? AND frame_id = ? AND ${unreviewed}`).bind(t, r.edition, r.frame_id, resultId),
      // this rejection isn't written yet, so the painter's earlier ones number GPT_BLOCK_AFTER - 1
      env.DB.prepare(
        `UPDATE volunteers SET blocked = 1 WHERE id = ?1 AND ${unreviewed.replace("?", "?2")}
           AND (SELECT COUNT(*) FROM results WHERE volunteer_id = ?1 AND edition = ?3 AND verdict = 'rejected') >= ?4
           AND (SELECT COUNT(*) FROM results WHERE volunteer_id = ?1 AND edition = ?3 AND verdict = 'rejected') >=
               (SELECT COUNT(*) FROM results WHERE volunteer_id = ?1 AND edition = ?3 AND verdict = 'accepted')`,
      ).bind(r.volunteer_id, resultId, r.edition, GPT_BLOCK_AFTER - 1),
    ];
  stmts.push(
    env.DB.prepare("UPDATE results SET verdict = ?, scores = ? WHERE id = ? AND verdict IS NULL")
      .bind(verdict, JSON.stringify(scores ?? null), resultId),
    env.DB.prepare("SELECT verdict FROM results WHERE id = ?").bind(resultId),
  );
  const applied = await env.DB.batch<{ verdict: string }>(stmts);
  return applied[applied.length - 1].results[0].verdict === verdict
    ? json({ ok: true }) : json({ error: "This result already has a different verdict" }, 409);
}

export async function pendingPublications(env: Env): Promise<Response> {
  const { results } = await env.DB.prepare(
    `SELECT * FROM (SELECT 'flux' AS edition, frame_id, result_id, created FROM map_publications
                    UNION ALL SELECT edition, frame_id, result_id, created FROM edition_publications)
     ORDER BY created, frame_id LIMIT 200`,
  ).all();
  return json(results.map(({ created, ...p }) => p));
}

export async function acknowledgePublications(req: Request, env: Env): Promise<Response> {
  const items: unknown = await req.json();
  if (!Array.isArray(items) || items.length > 200 || items.some((p) =>
    !p || typeof p.frame_id !== "string" || !/^h\d+_f-?\d+_-?\d+$/.test(p.frame_id) ||
    !Number.isSafeInteger(p.result_id) || p.result_id < 1 || (p.edition !== undefined && !isEdition(p.edition))))
    return json({ error: "Send up to 200 frame and result IDs" }, 400);
  if (items.length) await env.DB.batch(items.map((p) => (p.edition ?? "flux") === "flux"
    ? env.DB.prepare("DELETE FROM map_publications WHERE frame_id = ? AND result_id = ?").bind(p.frame_id, p.result_id)
    : env.DB.prepare("DELETE FROM edition_publications WHERE edition = ? AND frame_id = ? AND result_id = ?")
      .bind(p.edition, p.frame_id, p.result_id)));
  return json({ ok: true });
}
