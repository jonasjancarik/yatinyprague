import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import {
  adminReportAction, claimCorrection, correctionHeartbeat, correctionsWaiting, looksLikeEmbeds, submitReport, suggestHint, where,
} from "../src/reports.ts";
import { adminVerdict } from "../src/review.ts";

// Reports and corrections, against SQLite with the real schema (the same D1 stand-in as the other tests).
function fixture() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  sqlite.exec(`INSERT INTO volunteers (id, name, token_hash, created) VALUES (1, 'Painter', 'a', 0), (2, 'Helper', 'b', 0);
    INSERT INTO frames (id, i, j, status, priority, accepted_result) VALUES ('h0_f0_0', 0, 0, 'accepted', 0, 1), ('h0_f1_0', 1, 0, 'pending', 0, NULL);
    INSERT INTO results (id, frame_id, lease_id, volunteer_id, kind, r2_key, created, verdict) VALUES (1, 'h0_f0_0', 'p1', 1, 'paint', 'k', 0, 'accepted');
    INSERT INTO frame_landmarks VALUES ('h0_f0_0', 'r14460907', 'Krannerova kašna', 'a small neo-Gothic stone fountain monument', 0.2, 0.46, 'left');`);
  const run = (sql: string, params: unknown[]) => sqlite.prepare(sql).all(...(params as never[]));
  const DB = {
    prepare(sql: string) {
      let params: unknown[] = [];
      const statement = {
        bind(...values: unknown[]) { params = values; return statement; },
        async first() { return sqlite.prepare(sql).get(...(params as never[])) ?? null; },
        async all() { return { results: run(sql, params) }; },
        async run() { sqlite.prepare(sql).run(...(params as never[])); return {}; },
        execute() { return { results: run(sql, params) }; },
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
  const post = (body: unknown, ip = "1.2.3.4") =>
    new Request("https://test.invalid/api/report", { method: "POST", body: JSON.stringify(body), headers: { "cf-connecting-ip": ip } });
  const action = async (id: number, body: unknown) =>
    (await adminReportAction(new Request("https://test.invalid/admin", { method: "POST", body: JSON.stringify(body) }), env, id));
  const verdict = async (id: number, v: string) =>
    (await adminVerdict(new Request("https://test.invalid/admin", { method: "POST", body: JSON.stringify({ verdict: v }) }), env as never, id));
  const report = (id: number) => ({ ...sqlite.prepare("SELECT status, hint, embeds, trial_result, lease_id FROM reports WHERE id = ?").get(id) });
  const noTurnstile = async () => true;
  /** a volunteer's trial of a claimed correction, as /api/correction/<lease>/embeds and /api/result leave it */
  const trial = (lease: string, resultId: number) => sqlite.exec(`
    UPDATE reports SET embeds = 'embeds-x.safetensors' WHERE lease_id = '${lease}';
    INSERT INTO results (id, frame_id, lease_id, volunteer_id, kind, r2_key, created) VALUES (${resultId}, 'h0_f0_0', '${lease}', 2, 'correction', 'k2', 0);
    UPDATE reports SET status = 'checking' WHERE lease_id = '${lease}' AND status = 'trying';`);
  return { sqlite, env, post, action, verdict, report, noTurnstile, trial };
}

test("visitors can report a painted frame, with a landmark or in their own words, a few times a day", async () => {
  const { env, post, sqlite, noTurnstile } = fixture();
  const ok = await submitReport(post({ frame: "h0_f0_0", x: 0.2, y: 0.45, landmark: "r14460907", note: "" }), env, noTurnstile);
  assert.deepEqual(await ok.json(), { ok: true });
  assert.equal((await submitReport(post({ frame: "h0_f1_0", x: 0.5, y: 0.5, note: "tree" }), env, noTurnstile)).status, 400); // not painted
  assert.equal((await submitReport(post({ frame: "h0_f0_0", x: 0.5, y: 0.5, note: "" }), env, noTurnstile)).status, 400); // says nothing
  assert.equal((await submitReport(post({ frame: "h0_f0_0", x: 0.5, y: 0.5, landmark: "n1" }), env, noTurnstile)).status, 400); // not in it
  for (let k = 1; k < 10; k++) await submitReport(post({ frame: "h0_f0_0", x: 0.5, y: 0.5, note: "statue" }), env, noTurnstile);
  assert.equal((await submitReport(post({ frame: "h0_f0_0", x: 0.5, y: 0.5, note: "statue" }), env, noTurnstile)).status, 429);
  assert.equal((await submitReport(post({ frame: "h0_f0_0", x: 0.5, y: 0.5, note: "statue" }, "5.6.7.8"), env, noTurnstile)).status, 200);
  const first = sqlite.prepare("SELECT frame_id, landmark, painting, status FROM reports WHERE id = 1").get();
  assert.deepEqual({ ...first }, { frame_id: "h0_f0_0", landmark: "r14460907", painting: 1, status: "open" });
});

test("a correction is tried by a volunteer, checked, and reaches the map only when the organiser uses it", async () => {
  const { env, post, action, verdict, report, sqlite, noTurnstile, trial } = fixture();
  await submitReport(post({ frame: "h0_f0_0", x: 0.2, y: 0.45, landmark: "r14460907" }), env, noTurnstile);
  assert.equal(await correctionsWaiting(env, 100), 0);
  assert.equal((await action(1, { action: "try", hint: "" })).status, 400);
  await action(1, { action: "try", hint: "Landmarks, not trees or other objects: a small neo-Gothic stone fountain monument, left." });
  assert.equal(await correctionsWaiting(env, 100), 1);

  assert.deepEqual({ ...(await claimCorrection(env, "c1", 1000, 100)) },
    { id: 1, frame_id: "h0_f0_0", hint: "Landmarks, not trees or other objects: a small neo-Gothic stone fountain monument, left." });
  assert.equal(await claimCorrection(env, "c2", 1000, 100), null); // taken
  assert.equal(await correctionHeartbeat(env, "c1", 2000), true);
  assert.equal((await action(1, { action: "dismiss" })).status, 409); // not while a trial is being made

  // the first trial fails the automatic check: the correction waits for someone else, embeddings and all
  trial("c1", 10);
  await verdict(10, "rejected");
  assert.deepEqual(report(1), { ...report(1), status: "waiting", embeds: null, lease_id: null });

  // the second passes and waits for the organiser; the map still has the old painting
  await claimCorrection(env, "c3", 1000, 100);
  trial("c3", 11);
  await verdict(11, "accepted");
  assert.equal(report(1).status, "review");
  assert.equal(report(1).trial_result, 11);
  assert.equal(sqlite.prepare("SELECT accepted_result FROM frames WHERE id = 'h0_f0_0'").get()!.accepted_result, 1);

  assert.deepEqual(await (await action(1, { action: "use" })).json(), { ok: true, status: "done" });
  assert.deepEqual({ ...sqlite.prepare("SELECT accepted_result, hint, embeds FROM frames WHERE id = 'h0_f0_0'").get() }, {
    accepted_result: 11, hint: "Landmarks, not trees or other objects: a small neo-Gothic stone fountain monument, left.", embeds: "embeds-x.safetensors",
  });
  assert.equal(sqlite.prepare("SELECT result_id FROM map_publications WHERE frame_id = 'h0_f0_0'").get()!.result_id, 11);
});

test("keeping the old painting leaves the map alone, and an expired claim goes to the next client", async () => {
  const { env, post, action, verdict, report, sqlite, noTurnstile, trial } = fixture();
  await submitReport(post({ frame: "h0_f0_0", x: 0.5, y: 0.5, note: "statue of a horse" }), env, noTurnstile);
  await action(1, { action: "try", hint: "Landmarks: a statue of a horse, in the centre." });
  await claimCorrection(env, "c1", 1000, 100);
  assert.equal((await claimCorrection(env, "c2", 1500, 1001))!.id, 1); // the first claim ran out
  assert.equal(await correctionHeartbeat(env, "c1", 3000), false);
  trial("c2", 12);
  await verdict(12, "accepted");
  assert.deepEqual(await (await action(1, { action: "keep" })).json(), { ok: true, status: "dismissed" });
  assert.equal(sqlite.prepare("SELECT accepted_result FROM frames WHERE id = 'h0_f0_0'").get()!.accepted_result, 1);
  assert.equal((await action(1, { action: "use" })).status, 409);
  assert.equal(report(1).status, "dismissed");
});

test("hint drafts and places read the way the prompt expects", () => {
  assert.equal(where(0.2, 0.46), "left");
  assert.equal(where(0.1, 0.9), "bottom left");
  assert.equal(where(0.65, 0.2), "top, a little right of the centre");
  assert.equal(suggestHint({ x: 0.2, y: 0.46, note: "", descr: "a small stone fountain", place: "left" }),
    "Landmarks, not trees or other objects: a small stone fountain, left.");
  assert.equal(suggestHint({ x: 0.5, y: 0.5, note: "a bronze horse statue. " }), "Landmarks: a bronze horse statue, in the centre.");
});

test("only a prompt embeddings file of the right shape is accepted", () => {
  const make = (shape: number[], dtype = "BF16", extra = 0) => {
    const head = new TextEncoder().encode(JSON.stringify({ prompt_embeds: { dtype, shape, data_offsets: [0, 2 * 512 * 7680] } }));
    const out = new Uint8Array(8 + head.length + 2 * 512 * 7680 + extra);
    new DataView(out.buffer).setBigUint64(0, BigInt(head.length), true);
    out.set(head, 8);
    return out;
  };
  assert.equal(looksLikeEmbeds(make([1, 512, 7680])), true);
  assert.equal(looksLikeEmbeds(make([1, 512, 7680], "F32")), false);
  assert.equal(looksLikeEmbeds(make([1, 256, 7680])), false);
  assert.equal(looksLikeEmbeds(make([1, 512, 7680], "BF16", 5)), false);
  assert.equal(looksLikeEmbeds(new Uint8Array(100)), false);
});
