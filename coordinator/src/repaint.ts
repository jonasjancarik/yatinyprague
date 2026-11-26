const json = (data: unknown, status = 200) => Response.json(data, { status });

export interface RepaintEnv {
  DB: D1Database;
  PIPELINE: string;
}

// Frames on the main map whose accepted painting came from another pipeline than the one
// clients run now (for example the 1024 px paintings from before the 2048 switch).
const OUTDATED = `SELECT f.id FROM frames f JOIN results r ON r.id = f.accepted_result
  WHERE f.status = 'accepted' AND r.edition = 'flux' AND COALESCE(r.pipeline, '') != ?1`;

/** GET /admin/repaint: how many frames on the main map were painted with an older pipeline, by painter.
 *  POST /admin/repaint {confirm: true}: send them back to be painted again. The old paintings stay in R2
 *  (their results are marked 'superseded'), the painters lose the credit for them, and the frames
 *  leave the map until they're repainted; admin.py repaint also clears and rebuilds the map's tiles. */
export async function adminRepaint(req: Request, env: RepaintEnv): Promise<Response> {
  const counts = () => env.DB.prepare(
    `SELECT r.pipeline, r.volunteer_id, v.name, COUNT(*) AS frames
     FROM frames f JOIN results r ON r.id = f.accepted_result JOIN volunteers v ON v.id = r.volunteer_id
     WHERE f.id IN (${OUTDATED}) GROUP BY r.pipeline, r.volunteer_id ORDER BY frames DESC`).bind(env.PIPELINE).all();
  if (req.method === "GET") {
    const { results } = await counts();
    return json({ pipeline: env.PIPELINE, frames: results.reduce((n, r) => n + (r.frames as number), 0), painters: results });
  }
  const { confirm } = (await req.json().catch(() => ({}))) as { confirm?: boolean };
  if (confirm !== true) return json({ error: "Send {\"confirm\": true} to requeue the frames" }, 400);
  const t = Math.floor(Date.now() / 1000);
  const p = env.PIPELINE;
  // One transaction. Every statement finds the frames through OUTDATED, so the frames update goes last.
  const applied = await env.DB.batch([
    env.DB.prepare(`SELECT COUNT(*) AS n FROM (${OUTDATED})`).bind(p),
    env.DB.prepare(
      `UPDATE volunteers SET accepted = MAX(0, accepted - (SELECT COUNT(*) FROM frames f JOIN results r ON r.id = f.accepted_result
         WHERE f.id IN (${OUTDATED}) AND r.volunteer_id = volunteers.id))
       WHERE id IN (SELECT r.volunteer_id FROM frames f JOIN results r ON r.id = f.accepted_result WHERE f.id IN (${OUTDATED}))`).bind(p),
    env.DB.prepare(`UPDATE results SET verdict = 'superseded'
       WHERE id IN (SELECT accepted_result FROM frames WHERE id IN (${OUTDATED}))`).bind(p),
    env.DB.prepare(`DELETE FROM map_publications WHERE frame_id IN (${OUTDATED})`).bind(p),
    env.DB.prepare(`UPDATE frames SET status = 'pending', accepted_result = NULL, lease_id = NULL, lease_until = NULL, updated = ?2
       WHERE id IN (${OUTDATED})`).bind(p, t),
  ]);
  return json({ ok: true, requeued: (applied[0].results[0] as { n: number }).n });
}

/** POST /admin/clear-tiles {edition?, view, cursor?}: delete up to 1000 of a view's map tiles from R2.
 *  Returns the cursor to send next, or null once the view has no tiles left. */
export async function clearTiles(req: Request, env: { BUCKET: R2Bucket }): Promise<Response> {
  const { edition, view, cursor } = (await req.json().catch(() => ({}))) as { edition?: string; view?: string; cursor?: string };
  if (!view || !/^h\d+$/.test(view)) return json({ error: "view must be like h0" }, 400);
  if (edition && edition !== "flux" && edition !== "gpt") return json({ error: "Unknown edition" }, 400);
  const prefix = `tiles/${edition && edition !== "flux" ? edition + "/" : ""}${view}/`;
  // R2 refuses a null cursor, which is what the first request sends
  const page = await env.BUCKET.list({ prefix, cursor: cursor || undefined, limit: 1000 });
  if (page.objects.length) await env.BUCKET.delete(page.objects.map((o) => o.key));
  return json({ deleted: page.objects.length, cursor: page.truncated ? page.cursor : null });
}
