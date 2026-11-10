import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { adminVerdict, acknowledgePublications, pendingPublications } from "../src/review.ts";

// Execute the handler's real SQL against SQLite, including batch rollback.
function fixture(kind = "paint") {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  sqlite.exec(`INSERT INTO volunteers (id, name, token_hash, created) VALUES (1, 'Painter', 'test', 0);
    INSERT INTO frames (id, i, j, status) VALUES ('h70_f1_0', 1, 0, 'submitted');`);
  sqlite.prepare("INSERT INTO results (id, frame_id, lease_id, volunteer_id, kind, r2_key, created) VALUES (1, 'h70_f1_0', 'lease', 1, ?, 'test.webp', 0)").run(kind);
  let failBatch = false;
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
      try {
        const results = statements.map((s, i) => {
          if (failBatch && i === 1) throw new Error("injected database failure");
          return s.execute();
        });
        sqlite.exec("COMMIT");
        return results;
      } catch (e) { sqlite.exec("ROLLBACK"); throw e; }
    },
  };
  const env = { DB };
  const request = (body: unknown) => new Request("https://test.invalid/admin", { method: "POST", body: JSON.stringify(body) });
  return {
    sqlite, env, request,
    verdict: (verdict: string) => adminVerdict(request({ verdict, scores: { test: true } }), env, 1),
    fail: () => { failBatch = true; },
    counts: () => sqlite.prepare("SELECT accepted, rejected, blocked FROM volunteers").get(),
    queue: () => sqlite.prepare("SELECT * FROM map_publications").all(),
  };
}

for (const [kind, verdict, good] of [["paint", "accepted", true], ["paint", "rejected", false],
  ["check", "match", true], ["check", "mismatch", false]] as const) {
  test(`${verdict} retries count once, including concurrent requests`, async () => {
    const f = fixture(kind);
    try {
      const responses = await Promise.all([f.verdict(verdict), f.verdict(verdict)]);
      assert.deepEqual(responses.map((r) => r.status), [200, 200]);
      assert.equal((await f.verdict(verdict)).status, 200);
      assert.equal(f.counts().accepted, good ? 1 : 0);
      assert.equal(f.counts().rejected, good ? 0 : 1);
      assert.equal(f.counts().blocked, 0);
      assert.equal(f.queue().length, verdict === "accepted" ? 1 : 0);
      const conflict = verdict === "accepted" ? "rejected" : verdict === "rejected" ? "accepted" : verdict === "match" ? "mismatch" : "match";
      assert.equal((await f.verdict(conflict)).status, 409);
      assert.equal(f.counts().accepted + f.counts().rejected, 1);
    } finally { f.sqlite.close(); }
  });
}

test("conflicting concurrent verdicts apply only the winning decision", async () => {
  const f = fixture();
  try {
    const responses = await Promise.all([f.verdict("accepted"), f.verdict("rejected")]);
    assert.deepEqual(responses.map((r) => r.status).sort(), [200, 409]);
    assert.equal(f.counts().accepted + f.counts().rejected, 1);
    assert.equal(f.sqlite.prepare("SELECT status FROM frames").get().status, "accepted");
  } finally { f.sqlite.close(); }
});

test("a failed batch rolls back counters, frame state, verdict and publication work", async () => {
  const f = fixture();
  try {
    f.fail();
    await assert.rejects(f.verdict("accepted"), /injected database failure/);
    assert.equal(f.counts().accepted, 0);
    assert.equal(f.queue().length, 0);
    assert.equal(f.sqlite.prepare("SELECT verdict FROM results").get().verdict, null);
    assert.equal(f.sqlite.prepare("SELECT status FROM frames").get().status, "submitted");
  } finally { f.sqlite.close(); }
});

test("publication survives verdict retries and only the matching acknowledgement clears it", async () => {
  const f = fixture();
  try {
    await f.verdict("accepted");
    const pending = await (await pendingPublications(f.env)).json();
    assert.deepEqual(pending, [{ edition: "flux", frame_id: "h70_f1_0", result_id: 1 }]);
    f.sqlite.exec("UPDATE map_publications SET result_id = 2");
    await acknowledgePublications(f.request(pending), f.env);
    assert.equal(f.queue().length, 1);
    assert.equal((await acknowledgePublications(f.request([{ frame_id: "h70_f1_0", result_id: 2 }]), f.env)).status, 200);
    assert.equal(f.queue().length, 0);
    await f.verdict("accepted");
    assert.equal(f.queue().length, 0);
  } finally { f.sqlite.close(); }
});

test("schema reapplication queues existing accepted paintings for repair", async () => {
  const f = fixture();
  try {
    await f.verdict("accepted");
    f.sqlite.exec("DELETE FROM map_publications");
    f.sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
    assert.equal(f.queue().length, 1);
    f.sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
    assert.equal(f.queue().length, 1);
  } finally { f.sqlite.close(); }
});
