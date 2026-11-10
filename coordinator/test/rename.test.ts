import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { isRandomName, randomName } from "../src/names.ts";
import { renameVolunteer, RENAMES_PER_DAY } from "../src/rename.ts";

// The real schema in SQLite, behind the small part of the D1 API the rename uses.
function fixture() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../schema.sql", import.meta.url), "utf8"));
  sqlite.exec(`INSERT INTO volunteers (id, name, token_hash, created) VALUES
    (1, 'Líný Kapr 31', 'a', 0), (2, 'Jonas', 'b', 0);`);
  const DB = {
    prepare(sql: string) {
      let params: unknown[] = [];
      const statement = {
        bind(...values: unknown[]) { params = values; return statement; },
        async first() { return sqlite.prepare(sql).get(...params) ?? null; },
        execute() { return sqlite.prepare(sql).run(...params); },
      };
      return statement;
    },
    async batch(statements: { execute(): unknown }[]) {
      sqlite.exec("BEGIN IMMEDIATE");
      try { const r = statements.map((s) => s.execute()); sqlite.exec("COMMIT"); return r; }
      catch (e) { sqlite.exec("ROLLBACK"); throw e; }
    },
  } as unknown as D1Database;
  const names = () => sqlite.prepare("SELECT id, name FROM volunteers ORDER BY id").all().map((r) => r.name);
  return { sqlite, rename: (id: number, name: unknown, t = 1000) => renameVolunteer(DB, id, name, "en", t), names };
}

test("a painter renames only themselves", async () => {
  const f = fixture();
  const r = await f.rename(1, "  Ondra   z Karlína ");
  assert.equal(r.status, 200);
  assert.equal(r.body.name, "Ondra z Karlína");
  assert.deepEqual(f.names(), ["Ondra z Karlína", "Jonas"]);
});

test("another painter's name is refused in any capitalisation", async () => {
  const f = fixture();
  assert.equal((await f.rename(1, "jONAS")).status, 409);
  assert.deepEqual(f.names(), ["Líný Kapr 31", "Jonas"]);
});

test("changing only the capitals of your own name is allowed", async () => {
  const f = fixture();
  assert.equal((await f.rename(2, "JONAS")).status, 200);
  assert.equal((await f.rename(2, "JONAS")).status, 400); // the same name again
});

test("sign-up rules apply", async () => {
  const f = fixture();
  for (const bad of ["x", "Your name", "<script>", "a".repeat(33), 42, undefined])
    assert.equal((await f.rename(1, bad)).status, 400, String(bad));
  assert.deepEqual(f.names(), ["Líný Kapr 31", "Jonas"]);
});

test(`at most ${RENAMES_PER_DAY} renames a day`, async () => {
  const f = fixture();
  for (let k = 0; k < RENAMES_PER_DAY; k++) assert.equal((await f.rename(1, `Name ${k}`, 1000 + k)).status, 200);
  assert.equal((await f.rename(1, "One more", 2000)).status, 429);
  assert.equal((await f.rename(1, "Next day", 1000 + 86400 + 10)).status, 200);
});

test("random names are recognised", () => {
  for (let k = 0; k < 20; k++) assert.ok(isRandomName(randomName()));
  assert.ok(!isRandomName("Jonas"));
  assert.ok(!isRandomName("Líný Kapr"));
});
