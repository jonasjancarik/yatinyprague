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

/** Tidy a chosen name, or explain what's wrong with it. */
export function cleanName(raw: string): { name?: string; problem?: string } {
  const name = raw.normalize("NFC").replace(/\s+/g, " ").trim();
  if (/^your name$/i.test(name))
    return { problem: "Put your own name in place of \"Your name\", or leave it out to get a random one." };
  if (name.length < 2) return { problem: "Pick a name with at least 2 characters." };
  if (name.length > 32) return { problem: "Pick a name with at most 32 characters." };
  if (!/^[\p{L}\p{N}][\p{L}\p{N} ._-]*$/u.test(name))
    return { problem: "Use letters, numbers, spaces, dots, dashes or underscores, starting with a letter or number." };
  return { name };
}
