import type { Env } from "./index";

const json = (data: unknown, status = 200) => Response.json(data, { status });

export async function adminVerdict(req: Request, env: Env, resultId: number): Promise<Response> {
  const { verdict, scores } = (await req.json()) as { verdict: string; scores?: unknown };
  const r = await env.DB.prepare("SELECT frame_id, volunteer_id, kind, verdict FROM results WHERE id = ?")
    .bind(resultId).first<{ frame_id: string; volunteer_id: number; kind: string; verdict: string | null }>();
  if (!r) return json({ error: "Unknown result" }, 404);
  const allowed = r.kind === "paint" ? ["accepted", "rejected"] : ["match", "mismatch"];
  if (!allowed.includes(verdict)) return json({ error: `Verdict must be one of ${allowed.join(", ")}` }, 400);
  if (r.verdict !== null)
    return r.verdict === verdict ? json({ ok: true }) : json({ error: "This result already has a different verdict" }, 409);

  const t = Math.floor(Date.now() / 1000);
  const good = verdict === "accepted" || verdict === "match";
  // D1 batches are transactions. Every side effect is guarded by the still-unreviewed
  // result; write its verdict last so concurrent requests and lost-response retries
  // cannot count a volunteer twice or repeat a frame transition.
  const unreviewed = "EXISTS (SELECT 1 FROM results WHERE id = ? AND verdict IS NULL)";
  const stmts = [env.DB.prepare(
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

export async function pendingPublications(env: Env): Promise<Response> {
  const { results } = await env.DB.prepare(
    "SELECT frame_id, result_id FROM map_publications ORDER BY created, frame_id LIMIT 200",
  ).all();
  return json(results);
}

export async function acknowledgePublications(req: Request, env: Env): Promise<Response> {
  const items: unknown = await req.json();
  if (!Array.isArray(items) || items.length > 200 || items.some((p) =>
    !p || typeof p.frame_id !== "string" || !/^h\d+_f-?\d+_-?\d+$/.test(p.frame_id) ||
    !Number.isSafeInteger(p.result_id) || p.result_id < 1))
    return json({ error: "Send up to 200 frame and result IDs" }, 400);
  if (items.length) await env.DB.batch(items.map((p) => env.DB.prepare(
    "DELETE FROM map_publications WHERE frame_id = ? AND result_id = ?",
  ).bind(p.frame_id, p.result_id)));
  return json({ ok: true });
}
