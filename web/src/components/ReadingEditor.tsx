import { useState } from "react";
import { Check, Ear, Headphones, Languages, Pencil } from "lucide-react";
import type { LyricToken } from "../types";
import { editableWord, scriptText, timecode } from "../notation";
import { readingInput, readingLanguage } from "../lyricEdits";

export function ReadingEditor({
  tokens,
  onApply,
  onHear,
  initialIndex = 0,
}: {
  initialIndex?: number;
  tokens: LyricToken[];
  onApply: (index: number, reading: string) => Promise<void>;
  onHear: (s: number, e: number) => void;
}) {
  const [index, setIndex] = useState(initialIndex);
  const [query, setQuery] = useState("");
  const [draft, setDraft] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const editable = tokens
    .map((token, i) => ({ token, i }))
    .filter(({ token }) => editableWord(token));
  const current = editable.find((row) => row.i === index) ?? editable[0];
  if (!current) return <p className="hint">Align lyrics to audition words and edit their readings.</p>;
  const { token, i } = current;
  const value = draft ?? token.reading;
  const apply = async () => {
    setBusy(true);
    setError("");
    try {
      await onApply(i, readingInput(value, readingLanguage(token)));
      setDraft(null);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="reading-editor">
      <div className="section-caption">
        <Languages size={15} /> Word readings
      </div>
      {editable.length > 20 && (
        <input
          type="search"
          aria-label="Find lyric word"
          placeholder="Find a word or reading…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      )}
      <div className="word-strip" aria-label="Choose a word">
        {editable
          .filter(({ token }) =>
            (token.surface + scriptText(token.reading, "hiragana")).toLowerCase().includes(scriptText(query, "hiragana").toLowerCase()),
          )
          .map((row) => (
            <button
              key={row.i}
              disabled={busy}
              className={row.i === i ? "chosen" : ""}
              aria-pressed={row.i === i}
              onClick={() => {
                setIndex(row.i);
                setDraft(null);
                setError("");
              }}
              title={`Line ${row.token.line + 1} · ${row.token.reading} · ${timecode(row.token.start ?? 0)}`}
            >
              {row.token.inserted ? `(${row.token.surface})` : row.token.surface}
              {row.token.corrected ? <Pencil size={9} /> : row.token.heard && <Ear size={9} aria-label="reading from the recording" />}
            </button>
          ))}
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void apply();
        }}
      >
        <label>
          Reading for {token.surface}
          <input
            aria-label={`Reading for ${token.surface}`}
            value={value}
            onChange={(e) => setDraft(e.target.value)}
            lang={token.language ?? "ja"}
          />
        </label>
        <span className="hint">
          {token.language === "zh" ? "Pinyin · hǎo or hao3" : token.language === "en" ? "Use hyphens to set syllable breaks, as in sing-ing." :
            `${scriptText(value, "hiragana")} · ${scriptText(value, "katakana")}`}
        </span>
        <div className="row">
          <button
            type="button"
            disabled={token.start == null || token.end == null}
            onClick={() => onHear(token.start!, token.end!)}
          >
            <Headphones size={14} /> Play
          </button>
          <button className="primary" disabled={busy || !value.trim() || draft === null || value === token.reading}>
            <Check size={14} /> Apply reading
          </button>
        </div>
      </form>
      {error && (
        <div role="alert" className="error">
          {error}
        </div>
      )}
    </div>
  );
}
