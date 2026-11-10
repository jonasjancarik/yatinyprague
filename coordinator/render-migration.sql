-- Adds the columns distributed rendering needs to a database created before it.
-- Run once, before schema.sql (which adds the new tables):
--   npx wrangler d1 execute pixel-praha --remote --file render-migration.sql
--   npx wrangler d1 execute pixel-praha --remote --file schema.sql
ALTER TABLE frames ADD COLUMN render_job TEXT;
ALTER TABLE frames ADD COLUMN render_until INTEGER;
ALTER TABLE volunteers ADD COLUMN rendered INTEGER NOT NULL DEFAULT 0;
ALTER TABLE volunteers ADD COLUMN render_rejected INTEGER NOT NULL DEFAULT 0;
