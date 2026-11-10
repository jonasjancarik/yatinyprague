-- Frames move: waiting_input -> pending -> claimed -> submitted -> accepted
-- (a rejected result sends the frame back to pending; an expired claim is
-- treated as pending again by the claim query)
-- view: the camera direction the frame belongs to (h70, h160, h250, h340); ids are
-- "<view>_f<i>_<j>". A database from before views needs views-migration.sql first.
CREATE TABLE IF NOT EXISTS frames (
  id TEXT PRIMARY KEY,
  view TEXT NOT NULL DEFAULT 'h70',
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
CREATE INDEX IF NOT EXISTS frames_view ON frames(view, status);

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

-- name changes, for the daily limit (old_name lets the organiser trace who was who)
CREATE TABLE IF NOT EXISTS renames (
  volunteer_id INTEGER NOT NULL,
  old_name TEXT NOT NULL,
  created INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS renames_volunteer ON renames(volunteer_id, created);

-- self-registration rate limit, per hashed IP address
CREATE TABLE IF NOT EXISTS registrations (
  ip_hash TEXT NOT NULL,
  created INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS registrations_ip ON registrations(ip_hash, created);

-- Accepted paintings stay here until thumbnails, affected map tiles and the
-- viewer version have all been published. Acknowledgement matches result_id,
-- so an older publisher cannot clear newer work for the same frame.
CREATE TABLE IF NOT EXISTS map_publications (
  frame_id TEXT PRIMARY KEY,
  result_id INTEGER NOT NULL,
  created INTEGER NOT NULL
);

-- Applying the schema also repairs publication gaps predating this queue.
-- Reapplying it safely queues a refresh of all accepted frames.
INSERT INTO map_publications (frame_id, result_id, created)
SELECT id, accepted_result, COALESCE(updated, 0) FROM frames
WHERE status = 'accepted' AND accepted_result IS NOT NULL
ON CONFLICT(frame_id) DO NOTHING;
