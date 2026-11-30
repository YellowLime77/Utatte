import type { LyricToken } from "./types";

const ms = (t: number) => Math.round(t * 1000) / 1000;

export function wordSpan(token: LyricToken) {
  const starts = token.morae.flatMap(m => m.start == null ? [] : [m.start]);
  const ends = token.morae.flatMap(m => m.end == null ? [] : [m.end]);
  return {
    start: starts.length ? Math.min(...starts) : token.start ?? null,
    end: ends.length ? Math.max(...ends) : token.end ?? null,
  };
}

export function timingLimits(tokens: LyricToken[], index: number, unit: number | null, duration: number) {
  const units = tokens.flatMap((t, ti) => t.morae.flatMap((m, mi) =>
    m.start != null && m.end != null ? [{ ti, mi, start: m.start, end: m.end }] : []));
  const prev = units.filter(u => u.ti < index || (u.ti === index && unit != null && u.mi < unit)).at(-1);
  const next = units.find(u => u.ti > index || (u.ti === index && unit != null && u.mi > unit));
  const { start, end } = unit == null ? wordSpan(tokens[index]) : tokens[index].morae[unit];
  const linkedLeft = prev && start != null && Math.abs(prev.end - start) < 0.0005 ? prev : null;
  const linkedRight = next && end != null && Math.abs(next.start - end) < 0.0005 ? next : null;
  return {
    linkedLeft, linkedRight,
    min: linkedLeft ? ms(linkedLeft.start + 0.001) : prev?.end ?? 0,
    max: linkedRight ? ms(linkedRight.end - 0.001) : next?.start ?? duration,
  };
}

export function retimeLyric(tokens: LyricToken[], index: number, unit: number | null, start: number, end: number,
  limits: ReturnType<typeof timingLimits>) {
  const word = tokens[index];
  const old = wordSpan(word);
  const hasUnitTiming = word.morae.some(m => m.start != null || m.end != null);
  const mapTime = (t: number | null, fraction: number) => {
    if (hasUnitTiming && old.start != null && old.end != null && old.end > old.start) {
      return t == null ? null : ms(start + (end - start) * (t - old.start) / (old.end - old.start));
    }
    return ms(start + (end - start) * fraction);
  };
  const n = word.morae.length;
  const morae = word.morae.map((m, i) => {
    if (unit != null) return i === unit ? { ...m, start, end } : m;
    return { ...m, start: mapTime(m.start, i / n), end: mapTime(m.end, (i + 1) / n) };
  });
  if (morae.some((m, i) => m.start != null && m.end != null && m.end <= m.start &&
    (word.morae[i].start == null || word.morae[i].start !== word.morae[i].end))) {
    throw new Error("Give each syllable at least one millisecond.");
  }
  const result = [...tokens];
  const updatedWord = unit == null ? { ...word, morae, start, end } : { ...word, morae };
  result[index] = { ...updatedWord, ...wordSpan(updatedWord) };
  for (const [unit, side, value] of [[limits.linkedLeft, "end", start], [limits.linkedRight, "start", end]] as const) {
    if (!unit || unit[side] === value) continue;
    const t = result[unit.ti];
    const updated = { ...t, morae: t.morae.map((m, i) => i === unit.mi ? { ...m, [side]: value } : m) };
    result[unit.ti] = { ...updated, ...wordSpan(updated) };
  }
  return result;
}

// Only replace the matching occurrence in the aligned source line. A separately
// edited source draft can be ahead of the alignment and must survive word edits.
export function replaceSourceWord(source: string, tokens: LyricToken[], index: number, surface: string) {
  const token = tokens[index];
  const lines = source.split("\n");
  const line = lines[token.line];
  if (token.inserted) return null;
  const written = (t: LyricToken) => t.line === token.line && !t.inserted;
  const aligned = tokens.filter(written).map(t => t.surface).join("");
  if (line == null || line.trim() !== aligned.trim() || !line.includes(aligned)) return null;
  const before = tokens.slice(0, index).filter(written).map(t => t.surface).join("");
  const offset = line.indexOf(aligned) + before.length;
  lines[token.line] = line.slice(0, offset) + surface + line.slice(offset + token.surface.length);
  return lines.join("\n");
}
