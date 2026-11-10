// Painter names: chosen by the person, or a random Prague-flavoured one.

const ADJECTIVES = [
  "Zlatý", "Stříbrný", "Modrý", "Zelený", "Rychlý", "Tichý", "Noční", "Ranní", "Veselý", "Bdělý",
  "Líný", "Mlhavý", "Starý", "Malý", "Velký", "Toulavý", "Šikovný", "Pečlivý", "Bystrý", "Odvážný",
];
const NOUNS = [
  "Holub", "Kos", "Vrabec", "Orloj", "Golem", "Rejsek", "Vodník", "Lev", "Kocour", "Jezevec",
  "Komín", "Most", "Ostrov", "Kámen", "Ježek", "Čáp", "Havran", "Sumec", "Kapr", "Datel",
];

export function randomName(): string {
  const pick = <T>(a: T[]) => a[Math.floor(Math.random() * a.length)];
  return `${pick(ADJECTIVES)} ${pick(NOUNS)} ${10 + Math.floor(Math.random() * 90)}`;
}

/** Whether a name looks like one randomName() hands out (so the client can suggest picking one). */
export function isRandomName(name: string): boolean {
  const m = name.match(/^(\S+) (\S+) (\d{2})$/);
  return !!m && ADJECTIVES.includes(m[1]) && NOUNS.includes(m[2]);
}

export type Lang = "en" | "cs";
export const lang = (x: unknown): Lang => (x === "cs" ? "cs" : "en");

/** Sign-up messages people see, in the language of the page or client that asked. */
export const MESSAGES = {
  en: {
    example: 'Put your own name in place of "Your name", or leave it out to get a random one.',
    short: "Pick a name with at least 2 characters.",
    long: "Pick a name with at most 32 characters.",
    chars: "Use letters, numbers, spaces, dots, dashes or underscores, starting with a letter or number.",
    taken: (name: string) => `Someone is already painting as "${name}". Pick another name.`,
    tooMany: "Too many new painters from this address in the last hour. Try again later, or reuse the key you already have.",
    same: (name: string) => `You're already painting as "${name}".`,
    tooManyRenames: "You've changed your name 5 times in the last day. Try again tomorrow.",
    renamed: (from: string, to: string) => `You're now painting as "${to}" (before: "${from}"). Your frames and place on the leaderboard stay yours.`,
  },
  cs: {
    example: "Místo „Your name“ napište své jméno, nebo pole nechte prázdné a dostanete náhodné.",
    short: "Jméno musí mít alespoň 2 znaky.",
    long: "Jméno může mít nejvýš 32 znaků.",
    chars: "Použijte písmena, číslice, mezery, tečky, pomlčky nebo podtržítka; na začátku musí být písmeno nebo číslice.",
    taken: (name: string) => `Pod jménem „${name}“ už někdo maluje. Zvolte si jiné.`,
    tooMany: "Z této adresy se za poslední hodinu přihlásilo příliš mnoho nových malířů. Zkuste to později, nebo použijte klíč, který už máte.",
    same: (name: string) => `Už malujete jako „${name}“.`,
    tooManyRenames: "Za poslední den jste jméno změnili už pětkrát. Zkuste to zítra.",
    renamed: (from: string, to: string) => `Teď malujete jako „${to}“ (předtím „${from}“). Vaše políčka i místo v žebříčku zůstávají.`,
  },
};

/** Tidy a chosen name, or explain what's wrong with it. */
export function cleanName(raw: string, l: Lang = "en"): { name?: string; problem?: string } {
  const m = MESSAGES[l];
  const name = raw.normalize("NFC").replace(/\s+/g, " ").trim();
  if (/^your name$/i.test(name)) return { problem: m.example };
  if (name.length < 2) return { problem: m.short };
  if (name.length > 32) return { problem: m.long };
  if (!/^[\p{L}\p{N}][\p{L}\p{N} ._-]*$/u.test(name)) return { problem: m.chars };
  return { name };
}
