-- One-off: drop everything from the earlier views (h70, h160, h250, h340, turned 62° from north)
-- before registering the views that face true north (h0, h90, h180, h270). Their frames cover
-- different ground, so nothing carries over: frames, renders, paintings and the painters' counts
-- all start again. Run it once, then schema.sql, then `admin.py frames` with the new plan:
--   npx wrangler d1 execute pixel-praha --remote --file reorient-migration.sql
-- Files in R2 under the old ids (inputs, renders, results, thumbnails, tiles) are no longer used.
DELETE FROM frame_sheets WHERE frame_id IN (SELECT id FROM frames WHERE view IN ('h70', 'h160', 'h250', 'h340'));
DELETE FROM leases WHERE substr(frame_id, 1, instr(frame_id, '_') - 1) IN ('h70', 'h160', 'h250', 'h340');
DELETE FROM results WHERE substr(frame_id, 1, instr(frame_id, '_') - 1) IN ('h70', 'h160', 'h250', 'h340');
DELETE FROM renders WHERE substr(frame_id, 1, instr(frame_id, '_') - 1) IN ('h70', 'h160', 'h250', 'h340');
DELETE FROM map_publications WHERE substr(frame_id, 1, instr(frame_id, '_') - 1) IN ('h70', 'h160', 'h250', 'h340');
DELETE FROM edition_frames WHERE substr(frame_id, 1, instr(frame_id, '_') - 1) IN ('h70', 'h160', 'h250', 'h340');
DELETE FROM edition_publications WHERE substr(frame_id, 1, instr(frame_id, '_') - 1) IN ('h70', 'h160', 'h250', 'h340');
DELETE FROM render_jobs;
DELETE FROM frames WHERE view IN ('h70', 'h160', 'h250', 'h340');
-- every painting and render so far was in the old views
UPDATE volunteers SET accepted = 0, rejected = 0, rendered = 0, render_rejected = 0;
