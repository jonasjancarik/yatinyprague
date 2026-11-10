import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { claimGpt } from "../src/gpt.ts";
import { acknowledgePublications, adminVerdict, pendingPublications } from "../src/review.ts";

// The GPT edition's SQL, run against SQLite with the real schema (same D1 stand-in as review.test.ts).
function fixture() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  sqlite.exec(`INSERT INTO volunteers (id, name, token_hash, created) VALUES (1, 'Painter', 'test', 0);
    INSERT INTO frames (id, i, j, status, priority) VALUES
      ('h70_f0_0', 0, 0, 'accepted', 0), ('h70_f1_0', 1, 0, 'pending', -10),
      ('h70_f2_0', 2, 0, 'waiting_input', 5), ('h70_f3_0', 3, 0, 'rendered', 5), ('h70_f4_0', 4, 0, 'claimed', -20);`);
  const DB = {
    prepare(sql: string) {
      let params: unknown[] = [];
      const statement = {
        bind(...values: unknown[]) { params = values; return statement; },
        async first() { return sqlite.prepare(sql).get(...params) ?? null; },
        async all() { return { results: sqlite.prepare(sql).all(...params) }; },
        async run() { sqlite.prepare(sql).run(...params); return {}; },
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
  const env = { DB } as never;
  const request = (body: unknown) => new Request("https://test.invalid/admin", { method: "POST", body: JSON.stringify(body) });
  let nextResult = 1;
  return {
    sqlite, env, request,
    claim: async (lease: string, t = 1000) => (await claimGpt(env, lease, t + 900, t))?.id ?? null,
    /** a submitted GPT painting of a claimed frame, as /api/result leaves it */
    submit(frame: string) {
      const id = nextResult++;
      sqlite.exec(`UPDATE edition_frames SET status = 'submitted' WHERE edition = 'gpt' AND frame_id = '${frame}'`);
      sqlite.prepare(`INSERT INTO results (id, frame_id, lease_id, volunteer_id, kind, r2_key, created, edition, cost)
                      VALUES (?, ?, ?, 1, 'paint', 'x.webp', 0, 'gpt', 0.07)`).run(id, frame, `lease-${id}`);
      return id;
    },
    verdict: (id: number, verdict: string) => adminVerdict(request({ verdict }), env, id),
    state: (frame: string) => sqlite.prepare("SELECT status, accepted_result FROM edition_frames WHERE edition = 'gpt' AND frame_id = ?").get(frame),
    volunteer: () => sqlite.prepare("SELECT accepted, rejected, blocked FROM volunteers WHERE id = 1").get(),
  };
}

test("claims hand out frames with a checked render, best priority first, never one frame twice", async () => {
  const f = fixture();
  try {
    // the main map's state doesn't matter (accepted, pending, claimed elsewhere), only having an input does
    assert.equal(await f.claim("a"), "h70_f0_0");
    assert.equal(await f.claim("b"), "h70_f1_0");
    assert.equal(await f.claim("c"), "h70_f4_0");
    assert.equal(await f.claim("d"), null);
    // a claim that ran out goes back into the pool; an accepted painting doesn't
    assert.equal(await f.claim("e", 5000), "h70_f0_0");
    assert.equal(f.sqlite.prepare("SELECT lease_id FROM edition_frames WHERE frame_id = 'h70_f0_0'").get().lease_id, "e");
  } finally { f.sqlite.close(); }
});

test("an accepted GPT painting goes on its own map and leaves the main leaderboard alone", async () => {
  const f = fixture();
  try {
    await f.claim("a");
    const id = f.submit("h70_f0_0");
    assert.equal((await f.verdict(id, "accepted")).status, 200);
    assert.equal((await f.verdict(id, "accepted")).status, 200); // retries are harmless
    assert.deepEqual({ ...f.state("h70_f0_0") }, { status: "accepted", accepted_result: id });
    assert.deepEqual({ ...f.volunteer() }, { accepted: 0, rejected: 0, blocked: 0 });
    assert.equal(await f.claim("b"), "h70_f1_0");
    const pending = await (await pendingPublications(f.env)).json();
    assert.deepEqual(pending, [{ edition: "gpt", frame_id: "h70_f0_0", result_id: id }]);
    // spot checks don't exist in this edition
    assert.equal((await f.verdict(id, "match")).status, 400);
    await acknowledgePublications(f.request(pending), f.env);
    assert.deepEqual(await (await pendingPublications(f.env)).json(), []);
  } finally { f.sqlite.close(); }
});

test("rejected GPT paintings are painted again and pause a key only after many failures", async () => {
  const f = fixture();
  try {
    for (let k = 1; k <= 10; k++) {
      assert.equal(await f.claim(`l${k}`, 1000 * k), "h70_f0_0");
      const id = f.submit("h70_f0_0");
      assert.equal((await f.verdict(id, "rejected")).status, 200);
      assert.equal(f.state("h70_f0_0").status, "pending");
      assert.equal(f.volunteer().blocked, k >= 10 ? 1 : 0, `after ${k} rejections`);
    }
    assert.equal(f.volunteer().rejected, 0);
  } finally { f.sqlite.close(); }
});
