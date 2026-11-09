-- People who want occasional email updates about Pixel Praha. Kept in their own database
-- (pixel-praha-newsletter, restricted to the EU), apart from the painting data.
-- A new sign-up has confirmed = NULL until the person presses the button behind the link
-- in the confirmation email; only confirmed addresses get updates. The Worker deletes
-- unconfirmed sign-ups after 7 days (cron in wrangler.jsonc).
CREATE TABLE subscribers (
  email TEXT PRIMARY KEY COLLATE NOCASE,
  -- language of the page or client they signed up from: 'en' or 'cs'
  lang TEXT NOT NULL DEFAULT 'en',
  -- 'website' or 'client' (the painting client in the terminal)
  source TEXT,
  signed_up TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  confirmed TEXT,
  -- when the last confirmation email went out, so repeated sign-ups don't flood the inbox
  confirmation_sent TEXT,
  -- random key in each person's confirm and unsubscribe links
  token TEXT NOT NULL UNIQUE
);

-- Sign-ups from the painting client per hashed IP address (it can't show Turnstile).
-- Rows older than a day are deleted every night.
CREATE TABLE client_signups (
  ip_hash TEXT NOT NULL,
  created INTEGER NOT NULL
);
CREATE INDEX client_signups_ip ON client_signups (ip_hash, created);
