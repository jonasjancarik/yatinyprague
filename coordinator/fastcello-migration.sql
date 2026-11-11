-- Switch the main map's painting model to FastCello (handful/fastcello-flux2-klein-4b).
-- Paintings from the previous LoRA have a different look and wouldn't match new neighbours, so every
-- frame painted, being painted or waiting for review goes back in the queue. Landmark hints keep their
-- text, but their prompt embeddings were made from the old prompt: list them first, then clear them
-- here and set each again afterwards with `admin.py hint FRAME --text "..."`, which makes new ones.
--
--   SELECT id, hint FROM frames WHERE hint IS NOT NULL;
UPDATE frames
SET status = 'pending', accepted_result = NULL, lease_id = NULL, lease_until = NULL, updated = unixepoch()
WHERE status IN ('accepted', 'submitted', 'claimed');
UPDATE frames SET hint = NULL, embeds = NULL WHERE hint IS NOT NULL OR embeds IS NOT NULL;
