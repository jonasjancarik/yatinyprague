-- Frames move: waiting_input -> pending -> claimed -> submitted -> accepted
-- (a rejected result sends the frame back to pending; an expired claim is
-- treated as pending again by the claim query)
CREATE TABLE IF NOT EXISTS frames (
  id TEXT PRIMARY KEY,
  i INTEGER NOT NULL,
  j INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'waiting_input',
  priority INTEGER NOT NULL DEFAULT 0,
  lease_id TEXT,
  lease_until INTEGER,
  accepted_result INTEGER,
  updated INTEGER
);
CREATE INDEX IF NOT EXISTS frames_status ON frames(status, priority, j, i);

CREATE TABLE IF NOT EXISTS volunteers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  token_hash TEXT NOT NULL UNIQUE,
  created INTEGER NOT NULL,
  blocked INTEGER NOT NULL DEFAULT 0,
  accepted INTEGER NOT NULL DEFAULT 0,
  rejected INTEGER NOT NULL DEFAULT 0
);

-- kind: 'paint' (a frame nobody has finished) or 'check' (repaint of an
-- accepted frame by someone else, to catch bad or fake results)
CREATE TABLE IF NOT EXISTS leases (
  id TEXT PRIMARY KEY,
  frame_id TEXT NOT NULL,
  volunteer_id INTEGER NOT NULL,
  kind TEXT NOT NULL,
  created INTEGER NOT NULL,
  expires INTEGER NOT NULL,
  done INTEGER NOT NULL DEFAULT 0
);

-- verdict: NULL (waiting for review), 'accepted', 'rejected', or for checks
-- 'match' / 'mismatch'
CREATE TABLE IF NOT EXISTS results (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  frame_id TEXT NOT NULL,
  lease_id TEXT NOT NULL UNIQUE,
  volunteer_id INTEGER NOT NULL,
  kind TEXT NOT NULL,
  r2_key TEXT NOT NULL,
  pipeline TEXT,
  device TEXT,
  seconds REAL,
  created INTEGER NOT NULL,
  verdict TEXT,
  scores TEXT
);
CREATE INDEX IF NOT EXISTS results_verdict ON results(verdict);

-- names are unique regardless of case ("Jonas" and "jonas" are the same painter)
CREATE UNIQUE INDEX IF NOT EXISTS volunteers_name ON volunteers(name COLLATE NOCASE);

-- self-registration rate limit, per hashed IP address
CREATE TABLE IF NOT EXISTS registrations (
  ip_hash TEXT NOT NULL,
  created INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS registrations_ip ON registrations(ip_hash, created);
