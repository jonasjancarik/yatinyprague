import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { adminRepaint } from "../src/repaint.ts";

const OLD = "flux2+hints", NEW = "flux2+hints+2048-fullref";

function fixture() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  sqlite.exec(`
    INSERT INTO volunteers (id, name, token_hash, created, accepted) VALUES (1, 'Old', 'a', 0, 3), (2, 'Both', 'b', 0, 3);
    INSERT INTO frames (id, i, j, status, accepted_result) VALUES
      ('h0_f0_0', 0, 0, 'accepted', 1), ('h0_f1_0', 1, 0, 'accepted', 2), ('h0_f2_0', 2, 0, 'accepted', 3),
      ('h0_f3_0', 3, 0, 'accepted', 4), ('h0_f4_0', 4, 0, 'pending', NULL);
    INSERT INTO results (id, frame_id, lease_id, volunteer_id, kind, r2_key, pipeline, created, verdict) VALUES
      (1, 'h0_f0_0', 'l1', 1, 'paint', 'a.webp', '${OLD}', 0, 'accepted'),
      (2, 'h0_f1_0', 'l2', 1, 'paint', 'b.webp', '${OLD}', 0, 'accepted'),
      (3, 'h0_f2_0', 'l3', 2, 'paint', 'c.webp', '${OLD}', 0, 'accepted'),
      (4, 'h0_f3_0', 'l4', 2, 'paint', 'd.webp', '${NEW}', 0, 'accepted'),
      (5, 'h0_f0_0', 'l5', 2, 'check', 'e.webp', '${OLD}', 0, 'match');
    DELETE FROM map_publications;
    INSERT INTO map_publications (frame_id, result_id, created) VALUES ('h0_f0_0', 1, 0), ('h0_f3_0', 4, 0);`);
  const DB = {
    prepare(sql: string) {
      let params: unknown[] = [];
      const statement = {
        bind(...values: unknown[]) { params = values; return statement; },
        async first() { return sqlite.prepare(sql).get(...params) ?? null; },
        async all() { return { results: sqlite.prepare(sql).all(...params) }; },
        execute() { return { results: sqlite.prepare(sql).all(...params) }; },
      };
      return statement;
    },
    async batch(statements: { execute(): unknown }[]) {
      sqlite.exec("BEGIN IMMEDIATE");
      try { const r = statements.map((s) => s.execute()); sqlite.exec("COMMIT"); return r; }
      catch (e) { sqlite.exec("ROLLBACK"); throw e; }
    },
  };
  const env = { DB, PIPELINE: NEW } as never;
  const call = (method: string, body?: unknown) =>
    adminRepaint(new Request("https://test.invalid/admin/repaint", { method, body: body && JSON.stringify(body) }), env);
  return { sqlite, call };
}

test("counting changes nothing", async () => {
  const f = fixture();
  const r = await (await f.call("GET")).json() as { frames: number; painters: { name: string; frames: number }[] };
  assert.equal(r.frames, 3);
  assert.deepEqual(r.painters.map((p) => [p.name, p.frames]), [["Old", 2], ["Both", 1]]);
  assert.equal((await f.call("POST", {})).status, 400);
  assert.equal(f.sqlite.prepare("SELECT COUNT(*) AS n FROM frames WHERE status = 'accepted'").get()!.n, 4);
});

test("requeues only older paintings, removes their credit and keeps the files", async () => {
  const f = fixture();
  const r = await (await f.call("POST", { confirm: true })).json() as { requeued: number };
  assert.equal(r.requeued, 3);
  assert.deepEqual(f.sqlite.prepare("SELECT id, status, accepted_result FROM frames ORDER BY id").all().map((x) => ({ ...x })), [
    { id: "h0_f0_0", status: "pending", accepted_result: null },
    { id: "h0_f1_0", status: "pending", accepted_result: null },
    { id: "h0_f2_0", status: "pending", accepted_result: null },
    { id: "h0_f3_0", status: "accepted", accepted_result: 4 },
    { id: "h0_f4_0", status: "pending", accepted_result: null },
  ]);
  assert.deepEqual(f.sqlite.prepare("SELECT accepted FROM volunteers ORDER BY id").all().map((x) => x.accepted), [1, 2]);
  assert.deepEqual(f.sqlite.prepare("SELECT id, verdict FROM results ORDER BY id").all().map((x) => x.verdict),
    ["superseded", "superseded", "superseded", "accepted", "match"]);
  assert.deepEqual(f.sqlite.prepare("SELECT frame_id FROM map_publications").all().map((x) => x.frame_id), ["h0_f3_0"]);
  // running it again finds nothing left
  assert.equal(((await (await f.call("POST", { confirm: true })).json()) as { requeued: number }).requeued, 0);
  assert.deepEqual(f.sqlite.prepare("SELECT accepted FROM volunteers ORDER BY id").all().map((x) => x.accepted), [1, 2]);
});
