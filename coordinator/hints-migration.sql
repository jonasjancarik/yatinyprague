-- Adds the landmark hint columns (schema.sql, admin.py hint) to a database created before them.
-- Run once:
--   npx wrangler d1 execute pixel-praha --remote --file hints-migration.sql
ALTER TABLE frames ADD COLUMN hint TEXT;
ALTER TABLE frames ADD COLUMN embeds TEXT;
