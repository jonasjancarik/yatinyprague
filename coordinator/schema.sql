-- Frames move: waiting_input -> [rendered ->] pending -> claimed -> submitted -> accepted
-- (a rejected result sends the frame back to pending; an expired claim is
-- treated as pending again by the claim query). 'rendered': a volunteer's 3D render
-- waits for the reviewer; renders uploaded by the organiser go straight to pending.
-- render_job/render_until: the render job working on the frame, until when.
-- view: the compass direction the frame's camera looks in (h0, h90, h180, h270); ids are
-- "<view>_f<i>_<j>". A database from before views needs views-migration.sql first.
CREATE TABLE IF NOT EXISTS frames (
  id TEXT PRIMARY KEY,
  view TEXT NOT NULL DEFAULT 'h0',
  i INTEGER NOT NULL,
  j INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'waiting_input',
  priority INTEGER NOT NULL DEFAULT 0,
  lease_id TEXT,
  lease_until INTEGER,
  accepted_result INTEGER,
  updated INTEGER,
  render_job TEXT,
  render_until INTEGER,
  -- landmarks the painting model should get right in this frame, added to its prompt
  -- ("Landmarks, not trees or other objects: ..."), and the prompt embeddings made from that prompt for the main
  -- map's painters (an asset name); both NULL for the plain prompt (admin.py hint)
  hint TEXT,
  embeds TEXT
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
  rejected INTEGER NOT NULL DEFAULT 0,
  rendered INTEGER NOT NULL DEFAULT 0,
  render_rejected INTEGER NOT NULL DEFAULT 0
);

-- kind: 'paint' (a frame nobody has finished) or 'check' (repaint of an
-- accepted frame by someone else, to catch bad or fake results).
-- edition: which map the painting is for: 'flux' (the volunteers' GPUs, frames.status) or
-- 'gpt' (OpenAI's image model on volunteers' own API keys, edition_frames). A database
-- from before editions needs gpt-migration.sql first.
CREATE TABLE IF NOT EXISTS leases (
  id TEXT PRIMARY KEY,
  frame_id TEXT NOT NULL,
  volunteer_id INTEGER NOT NULL,
  kind TEXT NOT NULL,
  created INTEGER NOT NULL,
  expires INTEGER NOT NULL,
  done INTEGER NOT NULL DEFAULT 0,
  edition TEXT NOT NULL DEFAULT 'flux'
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
  scores TEXT,
  edition TEXT NOT NULL DEFAULT 'flux',
  cost REAL, -- US dollars the painter's API key paid for this painting (gpt edition), as the client reported it
  gpu_peak_gb REAL -- the most GPU memory the painter's computer used for this frame, as its client reported it
);
CREATE INDEX IF NOT EXISTS results_verdict ON results(verdict);
CREATE INDEX IF NOT EXISTS results_edition ON results(edition, volunteer_id, verdict);

-- The state of each frame in an edition other than 'flux' (whose state is in frames itself):
-- pending -> claimed -> submitted -> accepted. A frame without a row here is waiting to be painted
-- in that edition as soon as frames says it has a checked 3D render.
CREATE TABLE IF NOT EXISTS edition_frames (
  edition TEXT NOT NULL,
  frame_id TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  lease_id TEXT,
  lease_until INTEGER,
  accepted_result INTEGER,
  updated INTEGER,
  PRIMARY KEY (edition, frame_id)
);
CREATE INDEX IF NOT EXISTS edition_frames_status ON edition_frames(edition, status);

-- like map_publications, for editions other than 'flux'
CREATE TABLE IF NOT EXISTS edition_publications (
  edition TEXT NOT NULL,
  frame_id TEXT NOT NULL,
  result_id INTEGER NOT NULL,
  created INTEGER NOT NULL,
  PRIMARY KEY (edition, frame_id)
);

-- IPR mesh sheets, in download order (rank: centre first). mirrored: 0 not yet,
-- 1 the raw ZIP is in R2 at sheets/<file>, 2 removed again because every frame using it
-- has a render. mirroring_since: a copy in progress (stale after 30 minutes).
CREATE TABLE IF NOT EXISTS sheets (
  name TEXT PRIMARY KEY,
  file TEXT NOT NULL,
  size_mb REAL NOT NULL,
  url TEXT NOT NULL,
  rank INTEGER NOT NULL,
  mirrored INTEGER NOT NULL DEFAULT 0,
  mirroring_since INTEGER,
  tries INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  updated INTEGER
);
CREATE INDEX IF NOT EXISTS sheets_mirror ON sheets(mirrored, rank);

-- which sheets each frame's render needs
CREATE TABLE IF NOT EXISTS frame_sheets (
  frame_id TEXT NOT NULL,
  sheet TEXT NOT NULL,
  PRIMARY KEY (frame_id, sheet)
);
CREATE INDEX IF NOT EXISTS frame_sheets_sheet ON frame_sheets(sheet);

-- a group of frames handed to one volunteer to render; frames: JSON [{id, kind}]
CREATE TABLE IF NOT EXISTS render_jobs (
  id TEXT PRIMARY KEY,
  volunteer_id INTEGER NOT NULL,
  frames TEXT NOT NULL,
  created INTEGER NOT NULL,
  expires INTEGER NOT NULL,
  done INTEGER NOT NULL DEFAULT 0
);

-- volunteers' renders. kind: 'render' (a frame without an input) or 'check' (a re-render of
-- a frame someone else rendered). verdict: NULL (waiting), 'accepted' / 'rejected', or for
-- checks 'match' / 'mismatch'
CREATE TABLE IF NOT EXISTS renders (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  frame_id TEXT NOT NULL,
  job_id TEXT NOT NULL,
  volunteer_id INTEGER NOT NULL,
  kind TEXT NOT NULL,
  r2_key TEXT NOT NULL,
  blender TEXT,
  seconds REAL,
  created INTEGER NOT NULL,
  verdict TEXT,
  scores TEXT,
  UNIQUE (job_id, frame_id)
);
CREATE INDEX IF NOT EXISTS renders_verdict ON renders(verdict);
CREATE INDEX IF NOT EXISTS renders_frame ON renders(frame_id);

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

-- Mistakes visitors report on the map (src/reports.ts), and the correction that fixes each:
-- open (new) -> waiting (the organiser wrote a hint; a volunteer's client takes it) -> trying (a
-- volunteer is encoding the hint and painting a trial) -> checking (the trial waits for the automatic
-- check) -> review (the organiser compares it with the old painting) -> done (the trial replaced it)
-- or dismissed. x, y: where on the frame the visitor tapped, 0-1 from its left and top edges.
-- ip_hash: a hashed IP address, for the rate limit only, cleared after a day.
CREATE TABLE IF NOT EXISTS reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  frame_id TEXT NOT NULL,
  x REAL NOT NULL,
  y REAL NOT NULL,
  landmark TEXT,
  note TEXT NOT NULL DEFAULT '',
  painting INTEGER,
  lang TEXT,
  ip_hash TEXT,
  created INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  hint TEXT,
  lease_id TEXT,
  lease_until INTEGER,
  embeds TEXT,
  trial_result INTEGER,
  updated INTEGER
);
CREATE INDEX IF NOT EXISTS reports_status ON reports(status, id);
CREATE INDEX IF NOT EXISTS reports_ip ON reports(ip_hash, created);

-- The landmarks OpenStreetMap has in each frame (pipeline/landmarks.py, admin.py landmarks), so the
-- report form can offer them: where each is in the frame (px, py: 0-1 from the left and top), what it
-- is in words for the prompt (descr), and the same place in words.
CREATE TABLE IF NOT EXISTS frame_landmarks (
  frame_id TEXT NOT NULL,
  osm_id TEXT NOT NULL,
  name TEXT,
  descr TEXT NOT NULL,
  px REAL NOT NULL,
  py REAL NOT NULL,
  place TEXT NOT NULL,
  PRIMARY KEY (frame_id, osm_id)
);
