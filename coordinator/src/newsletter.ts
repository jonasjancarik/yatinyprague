// Email updates: sign-up from the website or the painting client, double opt-in, unsubscribe,
// and the privacy page. Modelled on the Mayrovka site (~/projects/mayrovka/worker/index.js).
//
// - Addresses live in their own EU-restricted D1 database (binding NEWS).
// - Nothing is sent to an address until its owner presses the button behind the link in the
//   confirmation email. Opening a link never changes anything by itself, because mail
//   scanners and previews open links too.
// - Unconfirmed sign-ups are deleted after 7 days (cron).
// - The website form is protected by Turnstile. The painting client can't show Turnstile, so it
//   may only sign up with a painter's key, and only a few times an hour per IP address.
// - The whole feature stays off (form hidden, client doesn't ask) until NEWSLETTER_FROM and both
//   Turnstile keys are set.

import type { Lang } from "./names";

type SendEmail = {
  send(message: { from: { email: string; name: string }; to: string; subject: string; text: string; html: string }): Promise<unknown>;
};

export interface NewsEnv {
  NEWS: D1Database;
  EMAIL?: SendEmail;
  NEWSLETTER_FROM?: string; // e.g. novinky@pixel-praha.cz; empty = feature off
  CONTACT_EMAIL?: string; // shown on the privacy page and in emails
  SITE_URL?: string; // the site's main address, used in email links; defaults to the request's
  TURNSTILE_SITEKEY?: string;
  TURNSTILE_SECRET?: string;
}

const RESEND_AFTER_MIN = 10;
const UNCONFIRMED_DAYS = 7;
const CLIENT_SIGNUPS_PER_HOUR = 5;
const CONTROLLER = "Jonas Jančařík";
const UPDATED = { en: "9 November 2026", cs: "9. listopadu 2026" };

export const newsletterEnabled = (env: NewsEnv) =>
  !!(env.NEWSLETTER_FROM && env.EMAIL && env.TURNSTILE_SITEKEY && env.TURNSTILE_SECRET);

const nowIso = () => new Date().toISOString().replace(/\.\d+Z$/, "Z");
const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
const newToken = () => [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
const validToken = (t: string) => /^[0-9a-f]{32}$/.test(t);
const validEmail = (e: string) => e.length <= 254 && /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(e);
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
const site = (env: NewsEnv, url: URL) => (env.SITE_URL || url.origin).replace(/\/$/, "");

/** Language for a page: ?lang=, then the subscriber's, then the browser's. */
function pageLang(req: Request, url: URL, stored?: string | null): Lang {
  const q = url.searchParams.get("lang");
  if (q === "cs" || q === "en") return q;
  if (stored === "cs" || stored === "en") return stored;
  return /^(cs|sk)\b/i.test(req.headers.get("accept-language") || "") ? "cs" : "en";
}

// ------------------------------------------------------------------ text

const TEXT = {
  en: {
    badEmail: "That doesn't look like an email address. Please check it.",
    verify: "We couldn't check that you're not a robot. Please try again.",
    tooMany: "Too many sign-ups from this address in the last hour. Please try again later.",
    failed: "Something went wrong. Please try again in a moment.",
    off: "Email updates aren't available yet.",
    sent: "Almost done: we've sent you an email. Open the link in it to confirm.",
    subject: "Confirm your Yet Another Tiny Prague updates",
    hello: "Hello,",
    intro: "thanks for your interest in updates about Yet Another Tiny Prague, the illustrated map of Prague “painted” by volunteers. Please confirm with this link:",
    introHtml: "thanks for your interest in updates about Yet Another Tiny Prague, the illustrated map of Prague “painted” by volunteers. Please confirm with the button:",
    button: "Confirm my updates",
    fallback: "If the button doesn't work, open this link:",
    notYou: `If you didn't sign up, just ignore this email. Without confirmation we won't send you anything else, and we'll delete the address within ${UNCONFIRMED_DAYS} days.`,
    how: "How we handle your address:",
    howLink: "privacy page",
    back: "Back to Yet Another Tiny Prague",
    confirm: {
      title: "Confirm your updates",
      ask: (e: string) => `Press the button to start getting occasional Yet Another Tiny Prague updates at <b>${e}</b>.`,
      button: "Confirm",
      done: "Thanks! You're signed up for Yet Another Tiny Prague updates. Every email we send has a link to unsubscribe.",
      already: (e: string) => `<b>${e}</b> is already confirmed. There's nothing more to do.`,
      unknown: `This link doesn't work any more. Sign-ups that aren't confirmed within ${UNCONFIRMED_DAYS} days are deleted; you can sign up again on the website.`,
    },
    unsub: {
      title: "Unsubscribe",
      ask: (e: string) => `Stop sending Yet Another Tiny Prague updates to <b>${e}</b>?`,
      button: "Unsubscribe",
      done: "You're unsubscribed, and your address has been deleted.",
      unknown: "This address isn't on the list any more.",
    },
    missing: "This link is incomplete. Open it straight from the email.",
  },
  cs: {
    badEmail: "Tohle nevypadá jako e-mailová adresa. Zkontrolujte ji prosím.",
    verify: "Nepodařilo se ověřit, že nejste robot. Zkuste to prosím znovu.",
    tooMany: "Z této adresy se za poslední hodinu přihlásilo příliš mnoho lidí. Zkuste to prosím později.",
    failed: "Něco se pokazilo. Zkuste to prosím za chvíli znovu.",
    off: "Novinky e-mailem zatím nejsou k dispozici.",
    sent: "Skoro hotovo: poslali jsme vám e-mail. Odběr potvrďte odkazem, který v něm najdete.",
    subject: "Potvrďte odběr novinek z Yet Another Tiny Prague",
    hello: "Dobrý den,",
    intro: "děkujeme za zájem o novinky z Yet Another Tiny Prague, ilustrované mapy Prahy, kterou „malují“ dobrovolníci. Odběr prosím potvrďte tímto odkazem:",
    introHtml: "děkujeme za zájem o novinky z Yet Another Tiny Prague, ilustrované mapy Prahy, kterou „malují“ dobrovolníci. Odběr prosím potvrďte tlačítkem:",
    button: "Potvrdit odběr novinek",
    fallback: "Kdyby tlačítko nefungovalo, otevřete tento odkaz:",
    notYou: `Pokud jste se k odběru nepřihlásili vy, tento e-mail jednoduše ignorujte. Bez potvrzení vám nic dalšího nepošleme a adresu do ${UNCONFIRMED_DAYS} dnů smažeme.`,
    how: "Jak s vaší adresou zacházíme:",
    howLink: "ochrana osobních údajů",
    back: "Zpět na Yet Another Tiny Prague",
    confirm: {
      title: "Potvrzení odběru",
      ask: (e: string) => `Tlačítkem potvrdíte, že chcete občas dostávat novinky z Yet Another Tiny Prague na adresu <b>${e}</b>.`,
      button: "Potvrdit",
      done: "Děkujeme! Odběr novinek z Yet Another Tiny Prague je potvrzený. V každém našem e-mailu najdete odkaz na odhlášení.",
      already: (e: string) => `Adresa <b>${e}</b> už je potvrzená. Není potřeba nic dalšího.`,
      unknown: `Tento odkaz už neplatí. Přihlášení, která nikdo do ${UNCONFIRMED_DAYS} dnů nepotvrdí, mažeme; na webu se můžete přihlásit znovu.`,
    },
    unsub: {
      title: "Odhlášení z novinek",
      ask: (e: string) => `Přestat posílat novinky z Yet Another Tiny Prague na adresu <b>${e}</b>?`,
      button: "Odhlásit",
      done: "Jste odhlášeni a vaši adresu jsme smazali.",
      unknown: "Tato adresa už v seznamu není.",
    },
    missing: "Odkaz není celý. Otevřete ho prosím přímo z e-mailu.",
  },
};

// ------------------------------------------------------------------ sign-up

/** GET /api/newsletter: whether sign-up is open, and the Turnstile site key for the form. */
export function newsletterConfig(env: NewsEnv): Response {
  return json({ enabled: newsletterEnabled(env), turnstile_sitekey: env.TURNSTILE_SITEKEY || null });
}

/**
 * POST /api/newsletter with JSON {email, lang, website?, turnstile?}.
 * From the website: needs a Turnstile token. From the painting client: needs a painter's key
 * (`isPainter`), and is limited per IP address. The answer is the same whether or not the address
 * was already on the list, so the form can't be used to find out who subscribes.
 */
export async function newsletterSignup(req: Request, env: NewsEnv, url: URL, isPainter: boolean): Promise<Response> {
  const origin = req.headers.get("origin");
  if (origin && origin !== url.origin) return json({ error: "Forbidden" }, 403);
  const body = (await req.json().catch(() => ({}))) as { email?: unknown; lang?: unknown; website?: unknown; turnstile?: unknown };
  const lang: Lang = body.lang === "cs" ? "cs" : "en";
  const t = TEXT[lang];
  if (!newsletterEnabled(env)) return json({ error: t.off }, 503);
  if (body.website) return json({ ok: true, message: t.sent }); // hidden field only robots fill in

  const email = String(body.email ?? "").trim().toLowerCase();
  if (!validEmail(email)) return json({ error: t.badEmail }, 400);

  let source: "website" | "client";
  if (isPainter && !body.turnstile) {
    source = "client";
    const ipHash = await hashIp(req);
    const since = Math.floor(Date.now() / 1000) - 3600;
    const n = await env.NEWS.prepare("SELECT COUNT(*) AS n FROM client_signups WHERE ip_hash = ? AND created > ?")
      .bind(ipHash, since).first<number>("n");
    if ((n ?? 0) >= CLIENT_SIGNUPS_PER_HOUR) return json({ error: t.tooMany }, 429);
    await env.NEWS.prepare("INSERT INTO client_signups (ip_hash, created) VALUES (?, ?)").bind(ipHash, since + 3600).run();
  } else {
    source = "website";
    if (!(await checkTurnstile(env, body.turnstile, req, url))) return json({ error: t.verify }, 400);
  }

  try {
    let row = await env.NEWS.prepare("SELECT token, confirmed, confirmation_sent FROM subscribers WHERE email = ?")
      .bind(email).first<{ token: string; confirmed: string | null; confirmation_sent: string | null }>();
    if (row?.confirmed) return json({ ok: true, message: t.sent }); // already subscribed, nothing to send
    if (!row) {
      row = { token: newToken(), confirmed: null, confirmation_sent: null };
      await env.NEWS.prepare("INSERT OR IGNORE INTO subscribers (email, lang, source, token) VALUES (?, ?, ?, ?)")
        .bind(email, lang, source, row.token).run();
    }
    if (row.confirmation_sent && Date.parse(row.confirmation_sent) > Date.now() - RESEND_AFTER_MIN * 60_000)
      return json({ ok: true, message: t.sent }); // one went out a moment ago
    await sendConfirmation(env, email, lang, `${site(env, url)}/newsletter/confirm?t=${row.token}&lang=${lang}`, site(env, url));
    await env.NEWS.prepare("UPDATE subscribers SET confirmation_sent = ? WHERE email = ?").bind(nowIso(), email).run();
  } catch (e) {
    console.error("newsletter sign-up failed", (e as Error).message ?? e);
    return json({ error: t.failed }, 500);
  }
  return json({ ok: true, message: t.sent });
}

async function hashIp(req: Request): Promise<string> {
  const ip = req.headers.get("cf-connecting-ip") || "local";
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode("pixel-praha-news:" + ip));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// https://developers.cloudflare.com/turnstile/get-started/server-side-validation/
export async function checkTurnstile(env: { TURNSTILE_SECRET?: string }, token: unknown, req: Request, url: URL,
                                     action = "newsletter"): Promise<boolean> {
  if (!env.TURNSTILE_SECRET) {
    console.error(`TURNSTILE_SECRET is missing; ${action} refused`);
    return false;
  }
  if (typeof token !== "string" || !token || token.length > 2048) return false;
  const form = new FormData();
  form.append("secret", env.TURNSTILE_SECRET);
  form.append("response", token);
  const ip = req.headers.get("cf-connecting-ip");
  if (ip) form.append("remoteip", ip);
  try {
    const res = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", { method: "POST", body: form });
    const r = (await res.json()) as { success?: boolean; hostname?: string; action?: string; "error-codes"?: string[] };
    if (!r.success) console.log("Turnstile refused", r["error-codes"]);
    // Cloudflare's test secrets (1x000…AA etc.) answer with hostname example.com and no action.
    if (/^[123]x0{30,}A{2}$/.test(env.TURNSTILE_SECRET)) return r.success === true;
    return r.success === true && r.hostname === url.hostname && r.action === action;
  } catch (e) {
    console.error("Turnstile check failed", e);
    return false;
  }
}

async function sendConfirmation(env: NewsEnv, email: string, lang: Lang, link: string, home: string): Promise<void> {
  const t = TEXT[lang];
  const privacy = `${home}/privacy?lang=${lang}`;
  const text = [t.hello, "", t.intro, "", link, "", t.notYou, "", `${t.how} ${privacy}`, "", "Yet Another Tiny Prague", home].join("\n");
  const html = `<!doctype html>
<html lang="${lang}"><body style="margin:0;padding:24px;background:#f5f2ec;font-family:Arial,Helvetica,sans-serif;color:#1f1d1a;line-height:1.5">
  <div style="max-width:520px;margin:0 auto;background:#fffdf9;border:1px solid #e2dcd0;border-radius:12px;padding:32px">
    <p style="margin:0 0 16px">${t.hello}</p>
    <p style="margin:0 0 24px">${t.introHtml}</p>
    <p style="margin:0 0 24px"><a href="${link}" style="display:inline-block;background:#c4501c;color:#ffffff;font-weight:bold;text-decoration:none;padding:14px 22px;border-radius:8px">${t.button}</a></p>
    <p style="margin:0 0 24px;font-size:14px;color:#6d685f">${t.fallback}<br><a href="${link}" style="color:#c4501c;word-break:break-all">${link}</a></p>
    <p style="margin:0 0 24px;font-size:14px;color:#6d685f">${t.notYou} ${t.how} <a href="${privacy}" style="color:#c4501c">${t.howLink}</a>.</p>
    <p style="margin:0;font-size:14px">Yet Another Tiny Prague<br><a href="${home}" style="color:#c4501c">${home.replace(/^https?:\/\//, "")}</a></p>
  </div>
</body></html>`;
  await env.EMAIL!.send({ from: { email: env.NEWSLETTER_FROM!, name: "Yet Another Tiny Prague" }, to: email, subject: t.subject, text, html });
}

// ------------------------------------------------------------------ confirm and unsubscribe

type Row = { email: string; lang: string; confirmed: string | null };

/** GET /newsletter/confirm?t=… and GET /newsletter/unsubscribe?t=…: a page with a button. */
export async function newsletterPage(req: Request, env: NewsEnv, url: URL, kind: "confirm" | "unsub"): Promise<Response> {
  const tok = url.searchParams.get("t") ?? "";
  let row: Row | null = null;
  let state: "missing" | "unknown" | "ask" | "already" | "done" | "error" = "missing";
  if (url.searchParams.has("done")) state = "done";
  else if (url.searchParams.has("error")) state = "error";
  else if (validToken(tok)) {
    try {
      row = await env.NEWS.prepare("SELECT email, lang, confirmed FROM subscribers WHERE token = ?").bind(tok).first<Row>();
      state = !row ? "unknown" : kind === "confirm" && row.confirmed ? "already" : "ask";
    } catch (e) {
      console.error("reading subscriber failed", e);
      state = "error";
    }
  }
  const lang = pageLang(req, url, row?.lang);
  const t = TEXT[lang];
  const k = t[kind];
  const e = esc(row?.email ?? "");
  const action = kind === "confirm" ? "/api/newsletter/confirm" : "/api/newsletter/unsubscribe";
  const body =
    state === "ask"
      ? `<p>${k.ask(e)}</p><form method="post" action="${action}?lang=${lang}"><input type="hidden" name="t" value="${tok}"><button type="submit">${k.button}</button></form>`
      : state === "already" ? `<p>${t.confirm.already(e)}</p>`
      : state === "done" ? `<p>${k.done}</p>`
      : state === "unknown" ? `<p>${k.unknown}</p>`
      : state === "error" ? `<p>${t.failed}</p>`
      : `<p>${t.missing}</p>`;
  return page(lang, k.title, `<h1>${k.title}</h1>${body}<p class="back"><a href="/?lang=${lang}">${t.back}</a></p>`, true);
}

/** POST /api/newsletter/confirm (form field t). */
export async function newsletterConfirm(req: Request, env: NewsEnv, url: URL): Promise<Response> {
  const form = await req.formData().catch(() => new FormData());
  const tok = String(form.get("t") ?? "");
  const lang = url.searchParams.get("lang") === "cs" ? "cs" : "en";
  if (!validToken(tok)) return Response.redirect(`${url.origin}/newsletter/confirm?lang=${lang}`, 303);
  try {
    await env.NEWS.prepare("UPDATE subscribers SET confirmed = ? WHERE token = ? AND confirmed IS NULL").bind(nowIso(), tok).run();
  } catch (e) {
    console.error("confirming subscriber failed", e);
    return Response.redirect(`${url.origin}/newsletter/confirm?lang=${lang}&error`, 303);
  }
  return Response.redirect(`${url.origin}/newsletter/confirm?lang=${lang}&done`, 303);
}

/**
 * POST /api/newsletter/unsubscribe: from the unsubscribe page (form field t), or one-click from
 * a mail program (RFC 8058: POST List-Unsubscribe=One-Click to the List-Unsubscribe URL,
 * https://<site>/api/newsletter/unsubscribe?t=<token>).
 */
export async function newsletterUnsubscribe(req: Request, env: NewsEnv, url: URL): Promise<Response> {
  const form = await req.formData().catch(() => new FormData());
  const tok = String(form.get("t") ?? url.searchParams.get("t") ?? "");
  const oneClick = form.get("List-Unsubscribe") === "One-Click";
  const lang = url.searchParams.get("lang") === "cs" ? "cs" : "en";
  if (!validToken(tok))
    return oneClick ? new Response("Invalid link", { status: 400 }) : Response.redirect(`${url.origin}/newsletter/unsubscribe?lang=${lang}`, 303);
  try {
    await env.NEWS.prepare("DELETE FROM subscribers WHERE token = ?").bind(tok).run();
  } catch (e) {
    console.error("deleting subscriber failed", e);
    return oneClick ? new Response("Error", { status: 500 }) : Response.redirect(`${url.origin}/newsletter/unsubscribe?lang=${lang}&error`, 303);
  }
  return oneClick ? new Response("Unsubscribed") : Response.redirect(`${url.origin}/newsletter/unsubscribe?lang=${lang}&done`, 303);
}

/** Nightly: forget sign-ups nobody confirmed, and old rate-limit rows. */
export async function newsletterCleanup(env: NewsEnv): Promise<void> {
  const cutoff = new Date(Date.now() - UNCONFIRMED_DAYS * 86400_000).toISOString().replace(/\.\d+Z$/, "Z");
  const a = await env.NEWS.prepare("DELETE FROM subscribers WHERE confirmed IS NULL AND signed_up < ?").bind(cutoff).run();
  const b = await env.NEWS.prepare("DELETE FROM client_signups WHERE created < ?").bind(Math.floor(Date.now() / 1000) - 86400).run();
  console.log(`deleted ${a.meta.changes} unconfirmed sign-ups and ${b.meta.changes} old client sign-up records`);
}

// ------------------------------------------------------------------ privacy page

export function privacyPage(req: Request, env: NewsEnv, url: URL): Response {
  const lang = pageLang(req, url);
  const contact = env.CONTACT_EMAIL ? `<a href="mailto:${esc(env.CONTACT_EMAIL)}">${esc(env.CONTACT_EMAIL)}</a>` : "";
  const other = lang === "cs" ? `<a href="?lang=en" lang="en">English</a>` : `<a href="?lang=cs" lang="cs">Česky</a>`;
  const en = `
<h1>Privacy</h1>
<p class="lead">What Yet Another Tiny Prague stores about you, why, and how to have it removed.</p>
<h2>Who is responsible</h2>
<p>Yet Another Tiny Prague is run by ${CONTROLLER}, who is the controller of the data described here.${contact ? ` Contact: ${contact}.` : ""}</p>
<h2>Email updates</h2>
<p>If you sign up for updates, we store your email address, the language you signed up in, whether you signed up on the website or in the “painting” client, and when you signed up and confirmed. On the website, Cloudflare Turnstile briefly looks at your IP address and browser details to tell people from robots; we don't store them. When you sign up from the “painting” client, a scrambled (hashed) form of your IP address is kept for a day, to limit how many sign-ups can come from one place.</p>
<p>We use your address only to send you a few emails a year about how the map is going. We don't sell it or pass it on, and we don't track whether you open our emails. The legal basis is your consent (Art. 6(1)(a) GDPR), which you give by signing up and confirming, and which you can withdraw at any time.</p>
<p>We keep your address until you unsubscribe. Every email has an unsubscribe link, and pressing it deletes your address straight away. If you don't confirm a sign-up within ${UNCONFIRMED_DAYS} days, we delete the address ourselves.</p>
<h2>“Painting” frames</h2>
<p>If you lend your computer to “paint” frames, we store the name you chose (shown publicly on the leaderboard), a scrambled form of your key, which frames you “painted” and when, how long each took, and the type of computer the client reports (for example "arm64 Mac"). Your “paintings” become part of the public map. To limit sign-ups, a scrambled form of your IP address is kept with each new painter sign-up for a day. We use this only to run the project you chose to take part in (Art. 6(1)(f) GDPR). To have your name removed, write to the contact address above.</p>
<h2>Reporting a mistake on the map</h2>
<p>If you report a mistake on the map, we store where on the map you tapped, the landmark you picked or the words you wrote, the language of the page, and when you sent it. We use them only to fix the map. To limit how many reports come from one place, a scrambled (hashed) form of your IP address is kept with the report for a day and then removed. If the site uses Cloudflare Turnstile for the form, it briefly looks at your IP address and browser details to tell people from robots; we don't store them.</p>
<h2>Who processes the data for us</h2>
<p>Cloudflare, Inc. hosts the website and stores the databases, “paintings” and map, and sends our emails, as our processor. The database of email addresses is restricted to the European Union. Cloudflare is a US company; where data reaches the US, this is covered by the EU–US Data Privacy Framework, which Cloudflare has joined.</p>
<h2>Your rights</h2>
<p>You have the right to find out what data we hold about you, to have it corrected or deleted, to withdraw consent at any time, to ask us to restrict processing, and to get your data in a machine-readable form. If you think we handle your data badly, you can complain to the Czech Office for Personal Data Protection (<a href="https://uoou.gov.cz/en">uoou.gov.cz</a>).</p>
<h2>Visiting the site</h2>
<p>We don't use analytics or advertising cookies. Cloudflare works with your IP address to deliver the pages, which is needed for the site to load. If you switch the language, only your own browser remembers it.</p>
<p class="updated">Last updated ${UPDATED.en}.</p>`;
  const cs = `
<h1>Ochrana osobních údajů</h1>
<p class="lead">Co o vás Yet Another Tiny Prague ukládá, k čemu to používá a jak to můžete nechat smazat.</p>
<h2>Kdo za údaje odpovídá</h2>
<p>Yet Another Tiny Prague provozuje ${CONTROLLER}, který je správcem zde popsaných údajů.${contact ? ` Kontakt: ${contact}.` : ""}</p>
<h2>Novinky e-mailem</h2>
<p>Když se přihlásíte k novinkám, uložíme vaši e-mailovou adresu, jazyk, ve kterém jste se přihlásili, jestli jste se přihlásili na webu, nebo v „malovacím“ programu, a kdy jste se přihlásili a kdy jste odběr potvrdili. Na webu služba Cloudflare Turnstile krátce posoudí vaši IP adresu a údaje o prohlížeči, aby poznala, že formulář neposílá robot; tyto údaje u sebe neukládáme. Při přihlášení z „malovacího“ programu uchováme na jeden den zašifrovanou (hashovanou) podobu vaší IP adresy, abychom omezili počet přihlášení z jednoho místa.</p>
<p>Adresu použijeme jen k tomu, abychom vám párkrát do roka poslali zprávu o tom, jak mapa postupuje. Nikomu ji neprodáváme ani nepředáváme a nesledujeme, jestli naše e-maily otevíráte. Údaje zpracováváme na základě vašeho souhlasu (čl. 6 odst. 1 písm. a GDPR), který dáváte přihlášením a potvrzením odběru a který můžete kdykoli odvolat.</p>
<p>Adresu držíme, dokud se neodhlásíte. Odkaz na odhlášení je v každém našem e-mailu a po jeho potvrzení adresu hned smažeme. Když přihlášení do ${UNCONFIRMED_DAYS} dnů nepotvrdíte, adresu smažeme sami.</p>
<h2>„Malování“ políček</h2>
<p>Když zapůjčíte svůj počítač k „malování“, uložíme jméno, které jste si zvolili (je veřejně vidět v žebříčku), zašifrovanou podobu vašeho klíče, která políčka jste „namalovali“ a kdy, jak dlouho každé trvalo a typ počítače, který program nahlásí (například „arm64 Mac“). Vaše obrázky se stanou součástí veřejné mapy. Abychom omezili počet nových přihlášení, uchováme u každého nového malíře na jeden den zašifrovanou podobu IP adresy. Tyto údaje používáme jen k provozu projektu, do kterého jste se rozhodli zapojit (čl. 6 odst. 1 písm. f GDPR). Pokud chcete své jméno odstranit, napište na kontaktní adresu výše.</p>
<h2>Nahlášení chyby v mapě</h2>
<p>Když v mapě nahlásíte chybu, uložíme, kam jste v mapě klepli, památku, kterou jste vybrali, nebo slova, která jste napsali, jazyk stránky a čas odeslání. Použijeme je jen k opravě mapy. Abychom omezili počet hlášení z jednoho místa, uchováme u hlášení na jeden den zašifrovanou (hashovanou) podobu vaší IP adresy a pak ji smažeme. Pokud web u formuláře používá Cloudflare Turnstile, ten krátce posoudí vaši IP adresu a údaje o prohlížeči, aby poznal, že formulář neposílá robot; tyto údaje u sebe neukládáme.</p>
<h2>Kdo s údaji pracuje za nás</h2>
<p>Web, databáze, obrázky a mapu i odesílání e-mailů zajišťuje společnost Cloudflare, Inc. jako náš zpracovatel. Databáze e-mailových adres je uložená v Evropské unii. Cloudflare je americká firma, a pokud se některé údaje dostanou do USA, děje se to na základě rámce EU–US Data Privacy Framework, ke kterému se Cloudflare připojil.</p>
<h2>Vaše práva</h2>
<p>Máte právo zjistit, jaké údaje o vás máme, nechat je opravit nebo smazat, kdykoli odvolat souhlas, požádat o omezení zpracování a dostat svoje údaje ve strojově čitelné podobě. Pokud si myslíte, že s vašimi údaji zacházíme špatně, můžete si stěžovat u Úřadu pro ochranu osobních údajů (<a href="https://uoou.gov.cz">uoou.gov.cz</a>).</p>
<h2>Při běžné návštěvě webu</h2>
<p>Nepoužíváme žádné analytické ani reklamní cookies. Cloudflare při doručení stránky pracuje s vaší IP adresou, jinak by se web nenačetl. Když si přepnete jazyk, zapamatuje si to jen váš prohlížeč.</p>
<p class="updated">Platí od ${UPDATED.cs}.</p>`;
  const title = lang === "cs" ? "Ochrana osobních údajů" : "Privacy";
  const back = TEXT[lang].back;
  return page(lang, title, `<p class="langs">${other}</p>${lang === "cs" ? cs : en}<p class="back"><a href="/?lang=${lang}">${back}</a></p>`, false);
}

// ------------------------------------------------------------------ page shell

function page(lang: Lang, title: string, content: string, privateLink: boolean): Response {
  const html = `<!doctype html>
<html lang="${lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${title} · Yet Another Tiny Prague</title>
<style>
  @font-face { font-family: "Bricolage Grotesque"; font-weight: 400 700; font-display: swap; src: url(/fonts/bricolage-latin-ext.woff2) format("woff2"); unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C4, U+2113, U+2C60-2C7F, U+A720-A7FF; }
  @font-face { font-family: "Bricolage Grotesque"; font-weight: 400 700; font-display: swap; src: url(/fonts/bricolage-latin.woff2) format("woff2"); unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD; }
  :root { --bg: #0f1f10; --ink: #ffffff; --muted: #a3ada3; --accent: #c6f19d; --accent-ink: #0f1f10; color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font: 400 17px/1.6 "Bricolage Grotesque", system-ui, sans-serif; }
  main { max-width: 720px; margin: 0 auto; padding: 56px 16px 72px; }
  h1 { margin: 0 0 18px; font-size: clamp(36px, 6vw, 56px); font-weight: 600; letter-spacing: -0.04em; line-height: 1; }
  h2 { margin: 36px 0 8px; font-size: 21px; font-weight: 600; letter-spacing: -0.01em; }
  p { margin: 0 0 12px; }
  .lead { font-size: 21px; line-height: 1.4; }
  a { color: inherit; text-underline-offset: .18em; }
  :focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
  button { font: inherit; font-weight: 600; border: 0; border-radius: 0; min-height: 48px; padding: 0 20px; background: var(--accent); color: var(--accent-ink); cursor: pointer; margin-top: 6px; }
  .back { margin-top: 32px; font-size: 15px; }
  .langs { float: right; margin: 4px 0 0 12px; font-size: 15px; }
  .updated { color: var(--muted); font-size: 15px; margin-top: 32px; }
</style>
</head>
<body><main><div class="card">${content}</div></main></body>
</html>`;
  const headers: Record<string, string> = { "content-type": "text/html; charset=utf-8" };
  if (privateLink) Object.assign(headers, { "cache-control": "no-store", "referrer-policy": "no-referrer", "x-robots-tag": "noindex" });
  return new Response(html, { headers });
}
