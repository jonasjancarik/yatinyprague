-- Adds the columns the GPT edition needs to a database created before it.
-- Run once, before schema.sql (which adds the new tables and indexes):
--   npx wrangler d1 execute pixel-praha --remote --file gpt-migration.sql
--   npx wrangler d1 execute pixel-praha --remote --file schema.sql
ALTER TABLE leases ADD COLUMN edition TEXT NOT NULL DEFAULT 'flux';
ALTER TABLE results ADD COLUMN edition TEXT NOT NULL DEFAULT 'flux';
ALTER TABLE results ADD COLUMN cost REAL;
