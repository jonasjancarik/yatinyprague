import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { adminHint, frameHint } from "../src/hints.ts";

// Landmark hints, against SQLite with the real schema (the same D1 stand-in as the other tests).
function fixture() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  sqlite.exec(`INSERT INTO frames (id, i, j, status, lease_id, accepted_result) VALUES
    ('h0_f0_0', 0, 0, 'accepted', 'old-lease', 7), ('h0_f1_0', 1, 0, 'claimed', 'lease-1', NULL);`);
  const DB = {
    prepare(sql: string) {
      let params: unknown[] = [];
      const statement = {
        bind(...values: unknown[]) { params = values; return statement; },
        async first() { return sqlite.prepare(sql).get(...params) ?? null; },
        async run() { sqlite.prepare(sql).run(...params); return {}; },
      };
      return statement;
    },
  };
  const assets = new Set(["embeds-abc.safetensors"]);
  const BUCKET = { async head(key: string) { return assets.has(key.replace(/^assets\//, "")) ? {} : null; } };
  const env = { DB, BUCKET } as never;
  const put = (frame: string, body: unknown) =>
    adminHint(new Request("https://test.invalid/admin", { method: "PUT", body: JSON.stringify(body) }), env, frame);
  const row = (id: string) => sqlite.prepare("SELECT status, lease_id, accepted_result, hint, embeds FROM frames WHERE id = ?").get(id);
  return { env, put, row };
}

test("a hint on an accepted frame queues it to be painted again, keeping the old painting on the map", async () => {
  const { env, put, row } = fixture();
  const r = await put("h0_f0_0", { hint: "Landmarks, not trees or other objects: a small stone fountain.", embeds: "embeds-abc.safetensors" });
  assert.deepEqual(await r.json(), { ok: true, status: "pending" });
  assert.deepEqual({ ...row("h0_f0_0") }, {
    status: "pending", lease_id: null, accepted_result: 7,
    hint: "Landmarks, not trees or other objects: a small stone fountain.", embeds: "embeds-abc.safetensors",
  });
  assert.deepEqual({ ...(await frameHint(env, "h0_f0_0")) }, { hint: "Landmarks, not trees or other objects: a small stone fountain.", embeds: "embeds-abc.safetensors" });
});

test("a frame being painted keeps its lease, and the answer says it goes on without the hint", async () => {
  const { put, row } = fixture();
  const r = await put("h0_f1_0", { hint: "x", embeds: "embeds-abc.safetensors" });
  assert.deepEqual(await r.json(), { ok: true, status: "claimed" });
  assert.equal(row("h0_f1_0")!.lease_id, "lease-1");
});

test("a hint needs uploaded embeddings, and clearing removes both", async () => {
  const { put, row } = fixture();
  assert.equal((await put("h0_f1_0", { hint: "x" })).status, 400);
  assert.equal((await put("h0_f1_0", { hint: "x", embeds: "embeds-missing.safetensors" })).status, 400);
  assert.equal((await put("h9_f9_9", { hint: "x", embeds: "embeds-abc.safetensors" })).status, 404);
  await put("h0_f1_0", { hint: "x", embeds: "embeds-abc.safetensors" });
  assert.equal((await put("h0_f1_0", { hint: null, embeds: null })).status, 200);
  assert.deepEqual({ hint: row("h0_f1_0")!.hint, embeds: row("h0_f1_0")!.embeds }, { hint: null, embeds: null });
});
