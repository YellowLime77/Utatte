import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowRight, Check, Ear, Headphones, Pencil, Search, X } from "lucide-react";
import { api } from "../api";
import { readingInput, readingLanguage } from "../lyricEdits";
import { editableWord, scriptText, timecode } from "../notation";
import type { LyricToken } from "../types";
import { replaceSourceWord, retimeLyric, timingLimits, wordSpan } from "../wordTiming";

export type WordField = "surface" | "start" | "end";

export function WordList({ tokens, onEdit, busy }: {
  tokens: LyricToken[]; onEdit: (i: number) => void; busy: boolean;
}) {
  const [query, setQuery] = useState("");
  const normalize = (s: string) => scriptText(s, "hiragana").toLowerCase();
  const words = tokens.map((token, i) => ({ token, i })).filter(({ token }) => editableWord(token));
  const search = normalize(query.trim());
  const matches = words.filter(({ token }) => normalize(token.surface + " " + token.reading).includes(search));
  if (!words.length) return <p className="dock-empty">Drag in the lyrics track to enter a phrase, or align the source lyrics above.</p>;
  return <div className="word-browser">
    <label className="search"><Search size={14} />
      <input type="search" aria-label="Find lyric word" placeholder="Find a word or reading…" value={query}
        onChange={e => setQuery(e.target.value)} />
    </label>
    <div className="word-strip">
      {matches.map(({ token, i }) => <button key={i} disabled={busy} onClick={() => onEdit(i)}
        title={`Edit ${token.surface} · Line ${token.line + 1}${token.inserted ? " · sung but not in the text"
          : token.heard ? ` · read ${token.reading} from the recording` : ""}`}>
        <strong>{token.inserted ? `(${token.surface})` : token.surface}{token.heard && !token.corrected && <Ear size={10} aria-label="reading from the recording" />}</strong>
        <small>{token.start == null ? "Untimed" : timecode(token.start)}</small>
      </button>)}
    </div>
    {!matches.length && <p className="hint">No matching words.</p>}
  </div>;
}

export function WordEditor({ tokens, index, field, initialUnit, source, duration, canHear, onHear, onClose, onApply }: {
  tokens: LyricToken[]; index: number; field: WordField; initialUnit: number | null;
  source: string; duration: number; canHear: boolean;
  onHear: (start: number, end: number) => void;
  onClose: () => void;
  onApply: (tokens: LyricToken[], source: string | null, next: number | null) => void;
}) {
  const token = tokens[index];
  const [draftTokens, setDraftTokens] = useState(tokens);
  const [unit, setUnit] = useState(initialUnit);
  const span = unit == null ? wordSpan(draftTokens[index]) : draftTokens[index].morae[unit];
  const [surface, setSurface] = useState(token.surface);
  const [reading, setReading] = useState(token.reading);
  const [start, setStart] = useState(span.start?.toFixed(3) ?? "");
  const [end, setEnd] = useState(span.end?.toFixed(3) ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);
  const limits = useMemo(() => timingLimits(draftTokens, index, unit, duration), [draftTokens, index, unit, duration]);
  const next = tokens.findIndex((t, i) => i > index && editableWord(t));
  const text = surface.trim();
  const changedSurface = text !== token.surface;
  const changedReading = reading.trim() !== token.reading;
  const newSource = changedSurface ? replaceSourceWord(source, tokens, index, text) : null;
  const a = start === "" ? null : Number(start), b = end === "" ? null : Number(end);
  const changedTiming = a !== (span.start == null ? null : Number(span.start.toFixed(3))) ||
    b !== (span.end == null ? null : Number(span.end.toFixed(3)));
  const changed = changedSurface || changedReading || changedTiming || draftTokens !== tokens;
  const validInterval = a != null && b != null && Number.isFinite(a) && Number.isFinite(b) && a >= 0 && a < b && b <= duration;
  const timingError = !changedTiming ? "" : !validInterval ? "Enter a start before the end, within this recording." :
    [a, b].some(t => Math.abs(t * 1000 - Math.round(t * 1000)) > 1e-7) ? "Use up to three decimal places for timing." :
    a < limits.min || b > limits.max ? `Keep this interval between ${limits.min.toFixed(3)} and ${limits.max.toFixed(3)} s to preserve its neighbours.` : "";
  const needsReading = changedReading || (changedTiming && !token.morae.length);
  const valid = text && (!needsReading || reading.trim()) && !timingError;

  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    el.querySelector("mark")?.scrollIntoView({ block: "nearest" });
    const input = el.querySelector<HTMLInputElement>(`[name="${field}"]`);
    input?.focus();
    input?.select();
    return () => el.close();
  }, [field]);

  function timedDraft() {
    return changedTiming && a != null && b != null ? retimeLyric(draftTokens, index, unit, a, b, limits) : draftTokens;
  }
  function changeUnit(nextUnit: number | null) {
    if (timingError) return;
    try {
      const draft = timedDraft();
      const range = nextUnit == null ? wordSpan(draft[index]) : draft[index].morae[nextUnit];
      setDraftTokens(draft);
      setUnit(nextUnit);
      setStart(range.start?.toFixed(3) ?? "");
      setEnd(range.end?.toFixed(3) ?? "");
      setError("");
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
  }
  async function apply(advance: boolean) {
    if (busy || !valid) return;
    setBusy(true);
    setError("");
    try {
      let result = token.morae.length ? timedDraft() : draftTokens;
      let word = result[index];
      if (needsReading) {
        const language = readingLanguage(word);
        word = await api.correctReading({ ...word, language }, readingInput(reading, language));
      }
      if (changedSurface) word = { ...word, surface: text };
      if (word !== result[index]) result = result.map((t, i) => i === index ? word : t);
      if (!token.morae.length && changedTiming && a != null && b != null) {
        result = retimeLyric(result, index, null, a, b, limits);
      }
      onApply(result, newSource, advance && next >= 0 ? next : null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }
  return <dialog ref={dialog} className="sheet word-dialog" aria-labelledby="word-editor-title"
    onCancel={e => { e.preventDefault(); if (!busy) onClose(); }}>
    <form onSubmit={e => { e.preventDefault(); void apply(false); }}>
      <header className="sheet-head"><Pencil size={17} /><h2 id="word-editor-title">Edit lyric word</h2>
        <button type="button" className="icon" disabled={busy} aria-label="Close word editor" onClick={onClose}><X size={15} /></button>
      </header>
      <div className="word-context"><small>Line {token.line + 1}</small><div>
        {tokens.map((t, i) => t.line !== token.line ? null : i === index
          ? <mark key={i}>{t.surface}</mark> : <span key={i}>{t.surface}</span>)}
      </div></div>
      <fieldset disabled={busy}>
        <div className="word-fields">
          <label>Written word<input name="surface" required value={surface} onChange={e => {
            if (token.language === "en" && reading === surface) setReading(e.target.value);
            setSurface(e.target.value);
          }} /></label>
          <label>{token.language === "en" ? "Sung spelling" : token.language === "zh" ? "Pinyin" : "Reading"}
            <input lang={token.language ?? "ja"} value={reading} onChange={e => setReading(e.target.value)} /></label>
        </div>
        {changedSurface && newSource == null && <p className="hint">The source line has separate edits. This spelling applies to the aligned word.</p>}
        <div className="word-section">{token.morae.length > 1
          ? <select aria-label="Timing interval" value={unit ?? "word"} onChange={e => changeUnit(e.target.value === "word" ? null : Number(e.target.value))}>
              <option value="word">Whole word</option>
              {token.morae.map((m, i) => <option key={i} value={i}>{i + 1} · {m.kana}</option>)}
            </select> : <h3>Word timing</h3>}
          {validInterval && <output>{Math.round((b - a) * 1000)} ms</output>}</div>
        <div className="word-fields timing-inputs">
          <label>Start (s)<input name="start" type="number" step=".001" value={start} onChange={e => setStart(e.target.value)} /></label>
          <label>End (s)<input name="end" type="number" step=".001" value={end} onChange={e => setEnd(e.target.value)} /></label>
        </div>
        {(limits.linkedLeft || limits.linkedRight) && <p className="hint">Shared edges also adjust the adjoining syllable.</p>}
        {timingError && <p className="error" role="alert">{timingError}</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </fieldset>
      <footer className="sheet-foot">
        <button type="button" disabled={!canHear || !validInterval} onClick={() => validInterval && onHear(a, b)}>
          <Headphones size={14} /> Play</button>
        <span className="grow" />
        {next >= 0 && <button type="button" disabled={busy || !valid} onClick={() => void apply(true)}>
          {changed ? "Apply & next" : "Next word"} <ArrowRight size={14} /></button>}
        <button className="primary" disabled={busy || !valid}><Check size={14} />{changed ? "Apply" : "Done"}</button>
      </footer>
    </form>
  </dialog>;
}
