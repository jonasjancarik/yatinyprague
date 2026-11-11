// Landmark hints: a few words added to one frame's prompt so the painting model gets a landmark right
// (a fountain's stone spire it would otherwise paint as a tree). admin.py hint writes them; claims hand
// them out with the frame.

export interface HintEnv {
  DB: D1Database;
  BUCKET: R2Bucket;
}

export type Hint = { hint: string | null; embeds: string | null };

const json = (data: unknown, status = 200) => Response.json(data, { status });

/** The landmark hint of a frame, if it has one. */
export async function frameHint(env: HintEnv, frameId: string): Promise<Hint> {
  return (await env.DB.prepare("SELECT hint, embeds FROM frames WHERE id = ?").bind(frameId).first<Hint>())
    ?? { hint: null, embeds: null };
}

/** Set or clear a frame's landmark hint (embeds: the prompt embeddings made from the hinted prompt,
 * already uploaded as an asset). An accepted frame goes back in the queue to be painted again with it;
 * the map keeps showing the old painting until the new one is accepted, and spot checks never compare
 * a painting with a repaint from a different prompt. A frame being painted or waiting for review goes
 * on without the hint; the status in the answer says so, and setting the hint again once it is
 * accepted repaints it. */
export async function adminHint(req: Request, env: HintEnv, frameId: string): Promise<Response> {
  const { hint, embeds } = (await req.json()) as { hint?: string | null; embeds?: string | null };
  if (!hint !== !embeds) return json({ error: "A hint needs its prompt embeddings, and clearing one clears both" }, 400);
  if (embeds && !(await env.BUCKET.head(`assets/${embeds}`))) return json({ error: `Upload the asset ${embeds} first` }, 400);
  const f = await env.DB.prepare(
    `UPDATE frames SET hint = ?1, embeds = ?2, updated = ?3,
       lease_id = CASE WHEN status = 'accepted' THEN NULL ELSE lease_id END,
       lease_until = CASE WHEN status = 'accepted' THEN NULL ELSE lease_until END,
       status = CASE WHEN status = 'accepted' THEN 'pending' ELSE status END
     WHERE id = ?4 RETURNING status`,
  ).bind(hint || null, embeds || null, Math.floor(Date.now() / 1000), frameId).first<{ status: string }>();
  return f ? json({ ok: true, status: f.status }) : json({ error: "Unknown frame" }, 404);
}
