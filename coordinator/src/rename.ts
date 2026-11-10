// Painters change their own name: the key in the request decides whose name changes,
// so nobody can rename anyone else. Same rules as sign-up, and at most RENAMES_PER_DAY a day.
import { cleanName, MESSAGES, type Lang } from "./names.ts"; // with the extension, so node --test can load it too

export const RENAMES_PER_DAY = 5;

type Result = { status: number; body: { name?: string; message?: string; error?: string } };

export async function renameVolunteer(db: D1Database, volunteerId: number, wanted: unknown, l: Lang, t: number): Promise<Result> {
  const m = MESSAGES[l];
  const c = cleanName(typeof wanted === "string" ? wanted : "", l);
  if (!c.name) return { status: 400, body: { error: c.problem } };
  const me = await db.prepare("SELECT name FROM volunteers WHERE id = ?").bind(volunteerId).first<{ name: string }>();
  if (!me) return { status: 404, body: { error: "Unknown painter" } };
  if (me.name === c.name) return { status: 400, body: { error: m.same(c.name) } };
  // another painter's name, in any capitalisation (changing only your own capitals is fine)
  const taken = await db.prepare("SELECT 1 FROM volunteers WHERE name = ? COLLATE NOCASE AND id != ?")
    .bind(c.name, volunteerId).first();
  if (taken) return { status: 409, body: { error: m.taken(c.name) } };
  const recent = await db.prepare("SELECT COUNT(*) AS n FROM renames WHERE volunteer_id = ? AND created > ?")
    .bind(volunteerId, t - 86400).first<{ n: number }>();
  if ((recent?.n ?? 0) >= RENAMES_PER_DAY) return { status: 429, body: { error: m.tooManyRenames } };
  try {
    await db.batch([
      db.prepare("UPDATE volunteers SET name = ? WHERE id = ?").bind(c.name, volunteerId),
      db.prepare("INSERT INTO renames (volunteer_id, old_name, created) VALUES (?, ?, ?)").bind(volunteerId, me.name, t),
    ]);
  } catch (e) {
    // someone took the name between the check and the update (the unique index refused it)
    if (/UNIQUE/i.test(String(e))) return { status: 409, body: { error: m.taken(c.name) } };
    throw e;
  }
  return { status: 200, body: { name: c.name, message: m.renamed(me.name, c.name) } };
}
