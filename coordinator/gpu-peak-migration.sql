-- Adds results.gpu_peak_gb (the most GPU memory a painting needed, as the client reported it)
-- to a database created before it. Run once, before deploying the Worker that writes it:
--   npx wrangler d1 execute pixel-praha --remote --file gpu-peak-migration.sql
ALTER TABLE results ADD COLUMN gpu_peak_gb REAL;
