// Pixel Praha coordinator: hands out map frames to volunteers' painting clients,
// collects their paintings, and shows progress.

export interface Env {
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

function paintParams(env: Env) {
  return { pipeline: env.PIPELINE, steps: +env.STEPS, guidance: +env.GUIDANCE, seed: +env.SEED };
}

// ---------------------------------------------------------------- volunteers

async function claim(req: Request, env: Env, v: Volunteer): Promise<Response> {
  const body = (await req.json().catch(() => ({}))) as { pipeline?: string };
  if (body.pipeline !== env.PIPELINE)
    return err(409, `This server paints with "${env.PIPELINE}". Please update your client.`);
  const t = now();
  const leaseId = crypto.randomUUID();
  const until = t + +env.LEASE_SECONDS;

  // Now and then, repaint a frame someone else already finished, to check both.
  if (Math.random() < +env.CHECK_RATE) {
    const f = await env.DB.prepare(
      `SELECT f.id, f.i, f.j FROM frames f JOIN results r ON r.id = f.accepted_result
       WHERE f.status = 'accepted' AND r.volunteer_id != ?1
         AND NOT EXISTS (SELECT 1 FROM results c WHERE c.frame_id = f.id AND c.kind = 'check')
       ORDER BY RANDOM() LIMIT 1`).bind(v.id).first<{ id: string; i: number; j: number }>();
    if (f) {
      await env.DB.prepare("INSERT INTO leases (id, frame_id, volunteer_id, kind, created, expires) VALUES (?, ?, ?, 'check', ?, ?)")
        .bind(leaseId, f.id, v.id, t, until).run();
      return json({ lease_id: leaseId, frame_id: f.id, lease_until: until, input_url: `/api/input/${f.id}`, params: paintParams(env) });
    }
  }

  const f = await env.DB.prepare(
    `UPDATE frames SET status = 'claimed', lease_id = ?1, lease_until = ?2, updated = ?3
     WHERE id = (SELECT id FROM frames
                 WHERE status = 'pending' OR (status = 'claimed' AND lease_until < ?3)
                 ORDER BY priority DESC, j, i LIMIT 1)
     RETURNING id, i, j`).bind(leaseId, until, t).first<{ id: string; i: number; j: number }>();
  if (!f) return new Response(null, { status: 204 });
  await env.DB.prepare("INSERT INTO leases (id, frame_id, volunteer_id, kind, created, expires) VALUES (?, ?, ?, 'paint', ?, ?)")
    .bind(leaseId, f.id, v.id, t, until).run();
  return json({ lease_id: leaseId, frame_id: f.id, lease_until: until, input_url: `/api/input/${f.id}`, params: paintParams(env) });
}

async function heartbeat(env: Env, v: Volunteer, leaseId: string): Promise<Response> {
  const until = now() + +env.LEASE_SECONDS;
  const lease = await env.DB.prepare("UPDATE leases SET expires = ? WHERE id = ? AND volunteer_id = ? AND done = 0 RETURNING frame_id, kind")
    .bind(until, leaseId, v.id).first<{ frame_id: string; kind: string }>();
  if (!lease) return err(404, "Unknown or finished lease");
  if (lease.kind === "paint") {
    const ok = await env.DB.prepare("UPDATE frames SET lease_until = ? WHERE id = ? AND lease_id = ? AND status = 'claimed' RETURNING id")
      .bind(until, lease.frame_id, leaseId).first();
    if (!ok) return err(409, "This frame was handed to someone else after your claim ran out");
  }
  return json({ lease_until: until });
}

async function submit(req: Request, env: Env, v: Volunteer, leaseId: string): Promise<Response> {
  const lease = await env.DB.prepare("SELECT frame_id, kind FROM leases WHERE id = ? AND volunteer_id = ? AND done = 0")
    .bind(leaseId, v.id).first<{ frame_id: string; kind: string }>();
  if (!lease) return err(404, "Unknown or finished lease");
  if (lease.kind === "paint") {
    const f = await env.DB.prepare("SELECT status, lease_id FROM frames WHERE id = ?").bind(lease.frame_id).first<{ status: string; lease_id: string }>();
    if (!f || f.status !== "claimed" || f.lease_id !== leaseId)
      return err(409, "This frame was handed to someone else after your claim ran out");
  }
  const bytes = new Uint8Array(await req.arrayBuffer());
  const isWebp = bytes.length > 12 && String.fromCharCode(...bytes.slice(0, 4)) === "RIFF" && String.fromCharCode(...bytes.slice(8, 12)) === "WEBP";
  if (!isWebp) return err(400, "Upload the painting as a WebP image");
  if (bytes.length > MAX_RESULT_BYTES) return err(413, "Painting is too large");

  const key = `results/${lease.frame_id}/${leaseId}.webp`;
  await env.BUCKET.put(key, bytes, { httpMetadata: { contentType: "image/webp" } });
  const t = now();
  await env.DB.batch([
    env.DB.prepare(`INSERT INTO results (frame_id, lease_id, volunteer_id, kind, r2_key, pipeline, device, seconds, created)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`)
      .bind(lease.frame_id, leaseId, v.id, lease.kind, key, req.headers.get("x-pipeline"),
            (req.headers.get("x-device") || "").slice(0, 80), +(req.headers.get("x-seconds") || 0), t),
    env.DB.prepare("UPDATE leases SET done = 1 WHERE id = ?").bind(leaseId),
    ...(lease.kind === "paint"
      ? [env.DB.prepare("UPDATE frames SET status = 'submitted', updated = ? WHERE id = ?").bind(t, lease.frame_id)]
      : []),
  ]);
  return json({ ok: true });
}

// --------------------------------------------------------------------- admin

async function adminFrames(req: Request, env: Env): Promise<Response> {
  const frames = (await req.json()) as { id: string; i: number; j: number; priority?: number }[];
  const stmts = frames.map((f) =>
    env.DB.prepare("INSERT INTO frames (id, i, j, priority, updated) VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET priority = excluded.priority")
      .bind(f.id, f.i, f.j, f.priority ?? 0, now()));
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

async function adminVerdict(req: Request, env: Env, resultId: number): Promise<Response> {
  const { verdict, scores } = (await req.json()) as { verdict: string; scores?: unknown };
  const r = await env.DB.prepare("SELECT frame_id, volunteer_id, kind FROM results WHERE id = ?").bind(resultId)
    .first<{ frame_id: string; volunteer_id: number; kind: string }>();
  if (!r) return err(404, "Unknown result");
  const allowed = r.kind === "paint" ? ["accepted", "rejected"] : ["match", "mismatch"];
  if (!allowed.includes(verdict)) return err(400, `Verdict must be one of ${allowed.join(", ")}`);
  const t = now();
  const good = verdict === "accepted" || verdict === "match";
  const stmts = [
    env.DB.prepare("UPDATE results SET verdict = ?, scores = ? WHERE id = ?").bind(verdict, JSON.stringify(scores ?? null), resultId),
    env.DB.prepare(`UPDATE volunteers SET ${good ? "accepted = accepted + 1" : "rejected = rejected + 1"} WHERE id = ?`).bind(r.volunteer_id),
  ];
  if (r.kind === "paint")
    stmts.push(verdict === "accepted"
      ? env.DB.prepare("UPDATE frames SET status = 'accepted', accepted_result = ?, updated = ? WHERE id = ?").bind(resultId, t, r.frame_id)
      : env.DB.prepare("UPDATE frames SET status = 'pending', lease_id = NULL, lease_until = NULL, updated = ? WHERE id = ?").bind(t, r.frame_id));
  // Stop handing out work to anyone whose paintings keep failing the checks.
  stmts.push(env.DB.prepare("UPDATE volunteers SET blocked = 1 WHERE id = ? AND rejected >= 3 AND rejected > accepted / 5").bind(r.volunteer_id));
  await env.DB.batch(stmts);
  return json({ ok: true });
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

    // public
    if (m === "GET" && p === "/") return new Response(PAGE, { headers: { "content-type": "text/html; charset=utf-8" } });
    if (m === "GET" && p === "/api/frames") {
      const { results } = await env.DB.prepare("SELECT id, i, j, status, accepted_result AS r FROM frames").all();
      return json(results);
    }
    if (m === "GET" && p === "/api/stats") {
      const { results: byStatus } = await env.DB.prepare("SELECT status, COUNT(*) AS n FROM frames GROUP BY status").all();
      const { results: people } = await env.DB.prepare("SELECT name, accepted FROM volunteers WHERE accepted > 0 ORDER BY accepted DESC LIMIT 20").all();
      return json({ frames: byStatus, volunteers: people });
    }
    let mm = p.match(/^\/api\/painting\/(\d+)$/);
    if (m === "GET" && mm) {
      const r = await env.DB.prepare("SELECT r2_key FROM results WHERE id = ?").bind(+mm[1]).first<{ r2_key: string }>();
      return r ? serveObject(env, r.r2_key, "public, max-age=86400, immutable") : err(404, "Not found");
    }

    // admin
    if (p.startsWith("/admin/")) {
      if (!isAdmin(req, env)) return err(401, "Admin token required");
      if (m === "POST" && p === "/admin/frames") return adminFrames(req, env);
      if (m === "POST" && p === "/admin/volunteers") {
        const { name } = (await req.json()) as { name: string };
        const token = [...crypto.getRandomValues(new Uint8Array(24))].map((b) => b.toString(16).padStart(2, "0")).join("");
        await env.DB.prepare("INSERT INTO volunteers (name, token_hash, created) VALUES (?, ?, ?)").bind(name, await sha256(token), now()).run();
        return json({ name, token });
      }
      if (m === "GET" && p === "/admin/submitted") {
        const { results } = await env.DB.prepare(
          `SELECT r.id, r.frame_id, r.kind, r.volunteer_id, v.name, r.device, r.seconds, f.accepted_result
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
      if (m === "GET" && p === "/api/me") return json({ name: v.name });
    }
    return err(404, "Not found");
  },
} satisfies ExportedHandler<Env>;

// ---------------------------------------------------------------------- page

const PAGE = /* html */ `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pixel Praha</title>
<style>
  :root { --bg:#f6f4ef; --ink:#1d1c1a; --muted:#6b675f; --line:#d9d4c9; --pending:#e4dfd3; --claimed:#f2c14e; --submitted:#7fb3d5; }
  @media (prefers-color-scheme: dark) { :root { --bg:#151515; --ink:#ece8df; --muted:#9a958b; --line:#333; --pending:#2a2824; --claimed:#b8892a; --submitted:#3d6e8f; } }
  body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, sans-serif; }
  main { max-width:1100px; margin:0 auto; padding:24px 16px; }
  h1 { margin:0 0 4px; font-size:26px; }
  p { margin:0 0 16px; color:var(--muted); }
  .stats { display:flex; flex-wrap:wrap; gap:8px 20px; margin-bottom:16px; }
  .stats b { font-size:20px; display:block; color:var(--ink); }
  .stats span { color:var(--muted); font-size:13px; }
  .map { overflow:auto; border:1px solid var(--line); border-radius:8px; background:var(--pending); }
  canvas { display:block; image-rendering:pixelated; }
  .key { display:flex; gap:14px; flex-wrap:wrap; font-size:13px; color:var(--muted); margin:10px 0 24px; }
  .key i { display:inline-block; width:11px; height:11px; border-radius:2px; margin-right:5px; vertical-align:-1px; }
  ol { padding-left:20px; margin:0; }
</style></head><body><main>
<h1>Pixel Praha</h1>
<p>Prague inside the Městský okruh, repainted as an isometric pixel-art map by volunteers' computers. Each square is one frame. Finished frames appear as they come in.</p>
<div class="stats" id="stats"></div>
<div class="map"><canvas id="c"></canvas></div>
<div class="key"><span><i style="background:var(--pending)"></i>Waiting for a painter</span><span><i style="background:var(--claimed)"></i>Being painted</span><span><i style="background:var(--submitted)"></i>Painted, waiting for a check</span></div>
<h2 style="font-size:17px;margin:0 0 6px">Top painters</h2><ol id="people"></ol>
<p style="margin-top:24px;font-size:13px">3D city model © IPR Praha (CC BY 4.0). Painting model: FLUX.2 klein with Marcelo Eduardo's pixel-map LoRA.</p>
</main><script>
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
async function load() {
  const [frames, stats] = await Promise.all([fetch('/api/frames').then(r => r.json()), fetch('/api/stats').then(r => r.json())]);
  const count = Object.fromEntries(stats.frames.map(s => [s.status, s.n]));
  const total = frames.length, done = count.accepted || 0;
  document.getElementById('stats').innerHTML =
    [[done + ' / ' + total, 'frames finished'], [(count.claimed || 0), 'being painted now'], [(count.submitted || 0), 'waiting for a check'], [stats.volunteers.length, 'people painting']]
    .map(([a, b]) => '<div><b>' + a + '</b><span>' + b + '</span></div>').join('');
  document.getElementById('people').innerHTML = stats.volunteers.map(v => '<li>' + v.name.replace(/[<&]/g, '') + ' · ' + v.accepted + ' frames</li>').join('') || '<li>No finished frames yet</li>';
  if (!frames.length) return;
  const is = frames.map(f => f.i), js = frames.map(f => f.j);
  const i0 = Math.min(...is), j0 = Math.min(...js), cols = Math.max(...is) - i0 + 1, rows = Math.max(...js) - j0 + 1;
  const cell = Math.max(12, Math.min(48, Math.floor(1060 / cols)));
  const c = document.getElementById('c'), g = c.getContext('2d');
  c.width = cols * cell; c.height = rows * cell;
  for (const f of frames) {
    const x = (f.i - i0) * cell, y = (f.j - j0) * cell;
    g.fillStyle = css('--' + (f.status === 'claimed' ? 'claimed' : f.status === 'submitted' ? 'submitted' : 'pending'));
    g.fillRect(x, y, cell, cell);
    if (f.status === 'accepted' && f.r) {
      const im = new Image();
      im.onload = () => g.drawImage(im, 128, 128, 768, 768, x, y, cell, cell);   // the 768 px block this frame owns
      im.src = '/api/painting/' + f.r;
    }
  }
}
load(); setInterval(load, 60000);
</script></body></html>`;
