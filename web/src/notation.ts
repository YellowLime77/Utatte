import { toHiragana, toKatakana } from "wanakana";
import type { Anchor, LabelDef, LyricLanguage, LyricToken, Region } from "./types";

export type Script = "original" | "hiragana" | "katakana" | "pinyin";
export function lyricScript(script: Script, language: LyricLanguage): Script {
  if (language === "ja" && script !== "pinyin") return script;
  if (language === "zh" && script === "pinyin") return script;
  return "original";
}
export const positionNames: Record<Anchor, string> = {
  start: "Before the syllable (onset)",
  end: "After the syllable (release)",
  between: "Between two syllables",
  span: "Over the syllables it covers",
};
export const anchors = Object.keys(positionNames) as Anchor[];

export function scriptText(text: string, script: Script) {
  if (script === "original" || script === "pinyin") return text;
  return text.replace(/[ぁ-ゖァ-ヺヽヾゝゞーｦ-ﾟ\u3099\u309a]+/gu, (part) => {
    const normalized = part.normalize("NFKC").normalize("NFD");
    return (
      script === "hiragana"
        ? toHiragana(normalized, { passRomaji: true, convertLongVowelMark: false }).replaceAll("ヽ", "ゝ")
        : toKatakana(normalized, { passRomaji: true }).replaceAll("ゝ", "ヽ")
    ).normalize("NFC");
  });
}

export function moraText(token: LyricToken, index: number, script: Script) {
  const unit = token.morae[index];
  if (token.language === "en") return unit.kana;
  if (script !== "original") return scriptText(unit.kana, script);
  const written = token.surface.normalize("NFKC");
  const reading = token.morae.map((m) => m.kana).join("");
  if (written.length === reading.length && scriptText(written, "hiragana") === scriptText(reading, "hiragana")) {
    const start = token.morae.slice(0, index).reduce((n, m) => n + m.kana.length, 0);
    return written.slice(start, start + unit.kana.length);
  }
  return unit.kana;
}

export function editableWord(token: LyricToken) {
  return token.morae.length > 0 || /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u.test(token.surface);
}

export function flattenMorae(tokens: LyricToken[] = [], script: Script = "original") {
  return tokens.flatMap((token, ti) => token.morae.flatMap((m, mi) =>
    m.start != null && m.end != null
      ? [{ ti, mi, start: m.start, end: m.end, kana: moraText(token, mi, script) }]
      : [],
  ));
}

type TimedUnit = { ti: number; mi: number; start: number; end: number };
type MoraRef = [number, number];

/** The syllable a between-syllables event centred at `t` is written next to: the one it leaves, so a
 * breath at the end of a line stays on that line. Mirrors `_between_index` in utatte/pipeline.py. */
function betweenIndex(units: TimedUnit[], t: number) {
  let k = -1;
  for (let i = 0; i < units.length && units[i].start <= t; i++) k = i;
  if (k < 0) return 0;
  const m = units[k];
  const inFirstHalf = t < m.end && t - m.start < m.end - t;
  return inFirstHalf && k > 0 && m.start - units[k - 1].end <= 0.35 ? k - 1 : k;
}

/** The syllables a technique covers and the one that carries its symbol on the lyric sheet.
 * Mirrors `attach_events` in utatte/pipeline.py, which does this for Analyzer results. */
export function attachToLyrics(units: TimedUnit[], region: Pick<Region, "start" | "end">, label?: LabelDef) {
  const covered = units.filter((u) => u.start < region.end && u.end > region.start);
  const morae: MoraRef[] = covered.map((u) => [u.ti, u.mi]);
  if (!units.length) return { morae, anchor_mora: null };
  const placement = label?.anchor ?? "span";
  if (placement === "between") {
    const u = units[betweenIndex(units, (region.start + region.end) / 2)];
    return { morae: morae.length ? morae : [[u.ti, u.mi] as MoraRef], anchor_mora: [u.ti, u.mi] as MoraRef };
  }
  // a timbre state is marked where it begins
  const at = placement === "span" && label?.category === "timbre" ? "start" : placement;
  const time = at === "start" ? region.start : at === "end" ? region.end : (region.start + region.end) / 2;
  let nearest: MoraRef | null = null;
  let distance = Infinity;
  for (const unit of covered.length ? covered : units) {
    const d = Math.max(unit.start - time, time - unit.end, 0);
    if (d < distance || (d === 0 && unit.start === time && at !== "end")) {
      distance = d;
      nearest = [unit.ti, unit.mi];
    }
  }
  // A mark in a gap between lyrics attaches to a syllable up to 350 ms away.
  const anchor_mora = covered.length > 0 || distance <= 0.35 ? nearest : null;
  if (!morae.length && anchor_mora) morae.push(anchor_mora);
  return { morae, anchor_mora };
}

export function clipTitle(name: string) {
  const parts = name.split("/");
  return parts.length >= 4 ? `${parts.at(-3)} · ${parts.at(-1)}` : name;
}
/** Path parts of a clip name that the short title leaves out, e.g. "Glissando · Control Group". */
export function clipContext(name: string, singer = "") {
  const parts = name.split("/");
  if (parts.length < 4) return "";
  const shown = new Set([parts.at(-3), parts.at(-1), singer]);
  return parts.filter((p) => p && !shown.has(p)).map((p) => p.replaceAll("_", " ")).join(" · ");
}
export function timecode(t: number, digits: 2 | 3 = 2) {
  const scale = 10 ** digits;
  const ticks = Math.max(0, Math.round(t * scale));
  return `${Math.floor(ticks / (60 * scale))
    .toString()
    .padStart(2, "0")}:${Math.floor((ticks / scale) % 60)
    .toString()
    .padStart(2, "0")}.${(ticks % scale).toString().padStart(digits, "0")}`;
}
