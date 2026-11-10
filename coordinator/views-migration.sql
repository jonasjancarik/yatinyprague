-- One-off: move a database from before the four views onto view-prefixed frame ids.
-- Everything painted so far is the original view, h70 (heading 70°). Run it once, before
-- schema.sql:
--   npx wrangler d1 execute pixel-praha --remote --file views-migration.sql
-- Paintings keep their storage keys (results.r2_key). Inputs, thumbnails and map tiles
-- live under the new ids, so re-upload inputs and remake thumbnails and tiles afterwards
-- (README, "Four views").
ALTER TABLE frames ADD COLUMN view TEXT NOT NULL DEFAULT 'h70';
UPDATE frames SET id = 'h70_' || id WHERE id GLOB 'f*';
UPDATE leases SET frame_id = 'h70_' || frame_id WHERE frame_id GLOB 'f*';
UPDATE results SET frame_id = 'h70_' || frame_id WHERE frame_id GLOB 'f*';
UPDATE map_publications SET frame_id = 'h70_' || frame_id WHERE frame_id GLOB 'f*';
