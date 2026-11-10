import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import {
  adminRenderVerdict, claimRenderJob, jpegSize, mirrorStep, pendingRenders, renderDone, serveSheet, uploadRender,
  SECOND_OPINION_AFTER,
} from "../src/render.ts";

// The real schema in SQLite behind the part of the D1 and R2 APIs the render code uses.
function fixture() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  sqlite.exec(`INSERT INTO volunteers (id, name, token_hash, created) VALUES (1, 'Ann', 'a', 0), (2, 'Bob', 'b', 0);
    INSERT INTO sheets (name, file, size_mb, url, rank) VALUES
      ('57-12', 'ML-57-12.zip', 0.001, 'https://ipr.test/57-12', 0),
      ('57-14', 'ML-57-14.zip', 0.001, 'https://ipr.test/57-14', 1),
      ('56-11', 'ML-56-11.zip', 0.001, 'https://ipr.test/56-11', 2);`);
  // h0 row j=0: frames 0..2 need 57-12 (+57-14 for 2); frame 5 needs only 56-11, far away
  const frames: [string, string, number, number, number, string[]][] = [
    ["h0_f0_0", "h0", 0, 0, -10, ["57-12"]], ["h0_f1_0", "h0", 1, 0, -20, ["57-12"]],
    ["h0_f2_0", "h0", 2, 0, -30, ["57-12", "57-14"]], ["h90_f0_0", "h90", 0, 0, -1000015, ["57-12"]],
    ["h0_f5_0", "h0", 5, 0, -900, ["56-11"]],
  ];
  for (const [id, view, i, j, priority, sheets] of frames) {
    sqlite.prepare("INSERT INTO frames (id, view, i, j, priority) VALUES (?, ?, ?, ?, ?)").run(id, view, i, j, priority);
    for (const s of sheets) sqlite.prepare("INSERT INTO frame_sheets VALUES (?, ?)").run(id, s);
  }
  const statement = (sql: string) => {
    let params: unknown[] = [];
    const st = {
      bind(...values: unknown[]) { params = values; return st; },
      async first() { return sqlite.prepare(sql).get(...params) ?? null; },
      async all() { return { results: sqlite.prepare(sql).all(...params) }; },
      async run() { sqlite.prepare(sql).run(...params); return {}; },
      execute() { return { results: sqlite.prepare(sql).all(...params) }; },
    };
    return st;
  };
  const DB = {
    prepare: statement,
    async batch(stmts: { execute(): unknown }[]) {
      sqlite.exec("BEGIN IMMEDIATE");
      try { const r = stmts.map((s) => s.execute()); sqlite.exec("COMMIT"); return r; }
      catch (e) { sqlite.exec("ROLLBACK"); throw e; }
    },
  };
  const objects = new Map<string, Uint8Array>();
  const body = (b: Uint8Array) => ({ body: new Blob([b]).stream(), size: b.length, httpEtag: '"x"', arrayBuffer: async () => b.buffer });
  const BUCKET = {
    async put(key: string, value: ArrayBuffer | Uint8Array | ReadableStream) {
      objects.set(key, value instanceof ReadableStream ? new Uint8Array(await new Response(value).arrayBuffer()) : new Uint8Array(value));
    },
    async get(key: string, o?: { range?: { suffix: number } }) {
      const b = objects.get(key);
      if (!b) return null;
      return body(o?.range?.suffix ? b.slice(-o.range.suffix) : b);
    },
    async delete(key: string) { objects.delete(key); },
    async head(key: string) { const b = objects.get(key); return b ? { size: b.length } : null; },
  };
  const env = { DB, BUCKET, RENDER_CHECK_RATE: "0" } as never;
  const post = (body: unknown) => new Request("https://t.invalid/", { method: "POST", body: JSON.stringify(body) });
  const claim = async (v: number, have: string[] = []) => {
    const r = await claimRenderJob(post({ have }), env, v);
    return r.status === 204 ? null : await r.json() as { job_id: string; frames: { id: string; kind: string }[]; sheets: { name: string; mirror_url: string | null }[] };
  };
  const upload = (v: number, job: string, frame: string, img = jpeg(2048, 2048)) =>
    uploadRender(new Request("https://t.invalid/", { method: "PUT", body: img }), env, v, job, frame);
  const status = (id: string) => (sqlite.prepare("SELECT status FROM frames WHERE id = ?").get(id) as { status: string }).status;
  return { sqlite, env, objects, claim, upload, status, post };
}

/** The start of a JPEG: just enough header for jpegSize. */
function jpeg(w: number, h: number): Uint8Array {
  return Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, 0xff, 0xc0, 0, 17, 8, h >> 8, h & 255, w >> 8, w & 255, 3, ...new Array(20).fill(0)]);
}

test("jpegSize reads width and height", () => {
  assert.deepEqual(jpegSize(jpeg(1024, 768)), [1024, 768]);
  assert.equal(jpegSize(new Uint8Array([1, 2, 3])), null);
});

test("a job groups the central frames of the first view that need the same sheets", async () => {
  const f = fixture();
  const job = await f.claim(1);
  // h90_f0_0 needs the same sheet, but the first view comes first
  assert.deepEqual(job!.frames.map((x) => x.id).sort(), ["h0_f0_0", "h0_f1_0"]);
  assert.deepEqual(job!.sheets.map((s) => s.name), ["57-12"]);
  assert.equal(job!.sheets[0].mirror_url, null);
  // the next volunteer gets the next group, not the same frames
  const other = await f.claim(2);
  assert.deepEqual(other!.frames.map((x) => x.id), ["h0_f2_0"]);
  const third = await f.claim(3);
  assert.deepEqual(third!.frames.map((x) => x.id), ["h0_f5_0"]);
  // only once the first view has nothing left to hand out does the next one start
  const fourth = await f.claim(4, ["57-12"]);
  assert.deepEqual(fourth!.frames.map((x) => x.id), ["h90_f0_0"]);
});

test("a client gets frames it can render from the sheets it already has", async () => {
  const f = fixture();
  const job = await f.claim(1, ["56-11"]);
  assert.deepEqual(job!.frames.map((x) => x.id), ["h0_f5_0"]);
});

test("uploads must be 1024 px JPEGs of frames in your own job", async () => {
  const f = fixture();
  const job = (await f.claim(1))!;
  assert.equal((await f.upload(1, job.job_id, "h0_f0_0", jpeg(512, 512))).status, 400);
  assert.equal((await f.upload(2, job.job_id, "h0_f0_0")).status, 404);
  assert.equal((await f.upload(1, job.job_id, "h0_f2_0")).status, 404);
  assert.equal((await f.upload(1, job.job_id, "h0_f0_0")).status, 200);
  assert.equal(f.status("h0_f0_0"), "rendered");
  assert.equal((await f.upload(1, job.job_id, "h0_f0_0")).status, 409); // already uploaded
  // stopping frees the frames that weren't rendered
  await renderDone(f.env, 1, job.job_id);
  assert.ok((await f.claim(2))!.frames.some((x) => x.id === "h0_f1_0"));
});

test("an accepted render becomes the input; a rejected one goes back to the pool", async () => {
  const f = fixture();
  const job = (await f.claim(1))!;
  await f.upload(1, job.job_id, "h0_f0_0");
  await f.upload(1, job.job_id, "h0_f1_0");
  const pending = await (await pendingRenders(f.env)).json() as { id: number; frame_id: string; neighbours: unknown[] }[];
  assert.equal(pending.length, 2);
  const [a, b] = pending;
  assert.equal((await adminRenderVerdict(f.post({ verdict: "accepted" }), f.env, a.id)).status, 200);
  assert.equal(f.status(a.frame_id), "pending");
  assert.ok(f.objects.has(`inputs/${a.frame_id}.jpg`));
  // its neighbour now has something to be compared with
  const again = await (await pendingRenders(f.env)).json() as { neighbours: { id: string; di: number; dj: number }[] }[];
  assert.deepEqual(again[0].neighbours, [{ id: "h0_f0_0", di: -1, dj: 0 }]);
  assert.equal((await adminRenderVerdict(f.post({ verdict: "rejected" }), f.env, b.id)).status, 200);
  assert.equal(f.status(b.frame_id), "waiting_input");
  assert.equal((await adminRenderVerdict(f.post({ verdict: "accepted" }), f.env, b.id)).status, 409);
  const v = f.sqlite.prepare("SELECT rendered, render_rejected FROM volunteers WHERE id = 1").get();
  assert.deepEqual({ ...v }, { rendered: 1, render_rejected: 1 });
});

test("a render nobody could check is offered to someone else after a while", async () => {
  const f = fixture();
  const job = (await f.claim(1, ["56-11"]))!;
  await f.upload(1, job.job_id, "h0_f5_0");
  f.sqlite.prepare("UPDATE frames SET updated = updated - ? WHERE id = 'h0_f5_0'").run(SECOND_OPINION_AFTER + 1);
  assert.equal(await f.claim(1, ["56-11"]).then((j) => j?.frames.some((x) => x.id === "h0_f5_0") ?? false), false);
  const second = (await f.claim(2, ["56-11"]))!;
  assert.deepEqual(second.frames.map((x) => x.id), ["h0_f5_0"]);
  assert.equal((await f.upload(2, second.job_id, "h0_f5_0")).status, 200);
  const pending = await (await pendingRenders(f.env)).json() as { volunteer_id: number; others: unknown[] }[];
  assert.deepEqual(pending.map((p) => p.others.length), [1, 1]);
});

test("the mirror copies the next needed sheet through IPR's cookie redirect, and drops finished ones", async () => {
  const f = fixture();
  const zip = Uint8Array.from([1, 2, 3, 0x50, 0x4b, 0x05, 0x06, ...new Array(18).fill(0)]);
  const realFetch = globalThis.fetch;
  (globalThis as Record<string, unknown>).FixedLengthStream = class { constructor() { return new TransformStream(); } };
  let sawCookie = false;
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    if (url === "https://ipr.test/57-12")
      return new Response(null, { status: 302, headers: { location: "/download", "set-cookie": "FedAuth=abc; path=/" } });
    sawCookie = new Headers(init?.headers).get("cookie") === "FedAuth=abc";
    return new Response(zip, { headers: { "content-length": String(zip.length) } });
  }) as typeof fetch;
  try {
    const r = await mirrorStep(f.env);
    assert.equal(r.mirrored, "57-12");
    assert.ok(sawCookie);
    assert.deepEqual(f.objects.get("sheets/ML-57-12.zip"), zip);
    // a job now points at the mirror
    const job = (await f.claim(1))!;
    assert.equal(job.sheets[0].mirror_url, "/api/sheet/57-12");
    // resuming a download that was already complete gets 416, not an error
    const past = await serveSheet(new Request("https://t.invalid/", { headers: { range: `bytes=${zip.length}-` } }), f.env, "57-12");
    assert.equal(past.status, 416);
    assert.equal(past.headers.get("content-range"), `bytes */${zip.length}`);
    // once every frame that needs the sheet has an input, the mirror deletes it
    f.sqlite.exec("UPDATE frames SET status = 'pending' WHERE id IN (SELECT frame_id FROM frame_sheets WHERE sheet = '57-12')");
    f.sqlite.exec("UPDATE sheets SET tries = 9 WHERE name != '57-12'"); // keep the step from fetching the others
    const r2 = await mirrorStep(f.env);
    assert.equal(r2.removed, 1);
    assert.equal(f.objects.has("sheets/ML-57-12.zip"), false);
  } finally { globalThis.fetch = realFetch; }
});

test("a broken download is not kept", async () => {
  const f = fixture();
  const realFetch = globalThis.fetch;
  (globalThis as Record<string, unknown>).FixedLengthStream = class { constructor() { return new TransformStream(); } };
  globalThis.fetch = (async () => new Response(new Uint8Array(30), { headers: { "content-length": "30" } })) as typeof fetch;
  try {
    const r = await mirrorStep(f.env);
    assert.equal(r.error, "the ZIP is incomplete");
    assert.equal(f.objects.size, 0);
    assert.equal((f.sqlite.prepare("SELECT mirrored, tries FROM sheets WHERE name = '57-12'").get() as { mirrored: number }).mirrored, 0);
  } finally { globalThis.fetch = realFetch; }
});
