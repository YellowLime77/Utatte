import { toHiragana } from "wanakana";
import { api } from "./api";
import type { LyricLanguage, LyricToken, Mora } from "./types";
import { replaceSourceWord, wordSpan } from "./wordTiming";

export type Range = [number, number];
export interface LyricInterval { ti: number; mi: number | null; start: number; end: number }
export type LyricEdit =
  | (LyricInterval & { kind: "surface" | "reading" })
  | { kind: "insert"; start: number; end: number };
const ms = (t: number) => Math.round(t * 1000) / 1000;

export function readingLanguage(token: LyricToken): LyricLanguage {
  return token.language ?? (!token.reading && /[a-z]/i.test(token.surface) ? "en" : "ja");
}

export function readingInput(text: string, language: LyricLanguage) {
  return language === "ja" ? toHiragana(text.trim()) : text.trim();
}

function distribute(units: Mora[], start: number, end: number) {
  if (!units.length) throw new Error("Enter lyrics with at least one sung syllable.");
  if (Math.round((end - start) * 1000) < units.length) throw new Error("Allow at least one millisecond per syllable.");
  const edge = (i: number) => i === 0 ? start : i === units.length ? end : ms(start + (end - start) * i / units.length);
  return units.map((m, i) => ({ ...m, start: edge(i), end: edge(i + 1) }));
}

async function readingUnits(text: string, language: LyricLanguage, start: number, end: number) {
  if (!text.trim()) throw new Error("Enter a sung syllable.");
  const seed: LyricToken = { language, surface: text, reading: "", morae: [], line: 0 };
  const result = await api.correctReading(seed, readingInput(text, language));
  return distribute(result.morae, start, end);
}

export function wordAroundGap(tokens: LyricToken[], start: number, end: number) {
  return tokens.findIndex(token => {
    const span = wordSpan(token);
    return span.start != null && span.end != null && span.start < start && span.end > end;
  });
}

function withMorae(token: LyricToken, morae: Mora[]): LyricToken {
  const language = readingLanguage(token);
  const reading = morae.map(m => m.kana).join(language === "zh" ? " " : language === "en" ? "-" : "");
  const next = { ...token, language, morae, reading, corrected: true };
  return { ...next, ...wordSpan(next) };
}

// A rest is a gap between sung units. It has no phonetic target or written character.
function spliceUnits(tokens: LyricToken[], ti: number, mi: number, remove: number, units: Mora[]) {
  const token = tokens[ti];
  const morae = [...token.morae.slice(0, mi), ...units, ...token.morae.slice(mi + remove)];
  return tokens.map((t, i) => i === ti ? withMorae(t, morae) : t);
}

/**
 * Deleting sung units turns their time into rests. A word left with nothing
 * sung keeps its written form and reading but loses its timing, so the source
 * lyrics still match and re-aligning leaves it silent.
 */
export function silenceLyrics(tokens: LyricToken[], units: LyricInterval[]) {
  const drop = new Map<number, Set<number> | "word">();
  for (const u of units) {
    const token = tokens[u.ti];
    if (!token || drop.get(u.ti) === "word") continue;
    if (u.mi == null) {
      drop.set(u.ti, "word");
      continue;
    }
    const m = token.morae[u.mi];
    if (!m || m.start !== u.start || m.end !== u.end) continue;
    drop.set(u.ti, ((drop.get(u.ti) as Set<number> | undefined) ?? new Set<number>()).add(u.mi));
  }
  if (!drop.size) return tokens;
  return tokens.flatMap((token, ti) => {
    const d = drop.get(ti);
    if (!d) return [token];
    const morae = d === "word" ? [] : token.morae.filter((_, mi) => !d.has(mi));
    if (!morae.some(m => m.start != null && m.end != null)) {
      // An inserted syllable has no written form to keep: deleting it removes it.
      if (token.inserted) return [];
      return [{ ...token, language: readingLanguage(token), morae: [], start: null, end: null, corrected: true }];
    }
    return [withMorae(token, morae)];
  });
}

export function lyricCutTime({ start, end }: LyricInterval, time: number, tolerance = 0) {
  const rounded = ms(time);
  const edge = Math.min(tolerance, (end - start) / 4);
  if (time <= start + edge || rounded - start < 0.000999) return start;
  if (time >= end - edge || end - rounded < 0.000999) return end;
  return rounded;
}

// Equal endpoints split the syllable. A dragged interval leaves silence between the surviving pieces.
export function cutLyric(tokens: LyricToken[], unit: LyricInterval, from: number, to = from) {
  if (unit.mi == null || !Number.isFinite(from) || !Number.isFinite(to)) return tokens;
  const original = tokens[unit.ti]?.morae[unit.mi];
  if (!original || original.start !== unit.start || original.end !== unit.end) return tokens;
  const { start, end } = unit;
  const left = lyricCutTime(unit, Math.min(from, to));
  const right = lyricCutTime(unit, Math.max(from, to));
  if (right <= start || left >= end || (left === start && right === end)) return tokens;
  const pieces: Mora[] = [];
  if (left > start) pieces.push({ ...original, end: left });
  if (right < end) pieces.push({ ...original, start: right });
  if (pieces.length === 1) {
    const next = { ...tokens[unit.ti], morae: tokens[unit.ti].morae.slice() };
    next.morae[unit.mi] = pieces[0];
    return tokens.map((token, ti) => ti === unit.ti ? { ...next, ...wordSpan(next), corrected: true } : token);
  }
  return spliceUnits(tokens, unit.ti, unit.mi, 1, pieces);
}

export async function applyLyricEdit(tokens: LyricToken[], source: string, language: LyricLanguage,
  edit: LyricEdit, value: string) {
  const { start, end } = edit;
  const text = value.trim();
  if (edit.kind !== "insert") {
    const token = tokens[edit.ti];
    if (edit.kind === "surface") {
      if (!text) throw new Error("Enter the written word.");
      if (text === token.surface) return { lyrics: tokens };
      const updatedSource = replaceSourceWord(source, tokens, edit.ti, text);
      return {
        lyrics: tokens.map((t, i) => i === edit.ti ? { ...t, surface: text, corrected: true } : t),
        lyricsText: updatedSource ?? undefined, sourceDiverged: updatedSource == null,
      };
    }
    const mi = edit.mi!;
    const old = token.morae[mi];
    if (text === old.kana) return { lyrics: tokens };
    if (!text) return { lyrics: silenceLyrics(tokens, [edit]) };
    const units = await readingUnits(text, readingLanguage(token), start, end);
    return { lyrics: spliceUnits(tokens, edit.ti, mi, 1, units) };
  }

  if (tokens.some(t => t.morae.some(m => m.start != null && m.end != null && m.start < end && m.end > start)))
    throw new Error("Choose an empty part of the lyrics track.");
  const inside = wordAroundGap(tokens, start, end);
  if (inside >= 0) {
    const word = tokens[inside];
    const mi = word.morae.findIndex(m => m.start != null && m.start >= end);
    if (mi < 0) throw new Error("Choose an empty part of the lyrics track.");
    return { lyrics: spliceUnits(tokens, inside, mi, 0, await readingUnits(text, readingLanguage(word), start, end)) };
  }
  const parsed = await api.parseLyrics(text, language);
  const units = distribute(parsed.flatMap(t => t.morae), start, end);
  let i = tokens.findIndex(t => (wordSpan(t).start ?? -1) >= end);
  if (i < 0) i = tokens.length;
  const line = tokens[i]?.line ?? tokens[i - 1]?.line ?? 0;
  let offset = 0;
  const inserted: LyricToken[] = parsed.map(t => {
    const word = { ...t, line, morae: units.slice(offset, offset + t.morae.length) };
    offset += word.morae.length;
    return { ...word, ...wordSpan(word) };
  });
  const space: LyricToken = { line, surface: " ", reading: "", morae: [], language: "en" };
  if (tokens[i - 1]?.line === line && /\p{Script=Latin}$/u.test(tokens[i - 1].surface) && /^\p{Script=Latin}/u.test(text)) inserted.unshift(space);
  if (tokens[i]?.line === line && /\p{Script=Latin}$/u.test(text) && /^\p{Script=Latin}/u.test(tokens[i].surface)) inserted.push(space);
  const lyrics = [...tokens.slice(0, i), ...inserted, ...tokens.slice(i)];
  const lines = source.split("\n");
  const original = tokens.filter(t => t.line === line && !t.inserted).map(t => t.surface).join("");
  if ((lines[line] ?? "").trim() !== original.trim()) return { lyrics, sourceDiverged: true };
  const written = lyrics.filter(t => t.line === line && !t.inserted).map(t => t.surface).join("");
  lines[line] = original ? (lines[line] ?? "").replace(original, () => written) : written;
  return { lyrics, lyricsText: lines.join("\n") };
}
