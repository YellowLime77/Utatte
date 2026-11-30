import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { readingInput, readingLanguage, wordAroundGap, type LyricEdit } from "../lyricEdits";
import type { LyricLanguage, LyricToken } from "../types";

export function InlineLyricEditor({ edit, tokens, language, onApply, onFeedback, onClose }: {
  edit: LyricEdit; tokens: LyricToken[]; language: LyricLanguage;
  onApply: (text: string, advance: boolean, focusTrack: boolean) => Promise<void>;
  onFeedback: (message: string) => void;
  onClose: (focusTrack: boolean) => void;
}) {
  const token = useMemo(() => tokens[edit.kind === "insert" ? wordAroundGap(tokens, edit.start, edit.end) : edit.ti], [edit, tokens]);
  const lang = token ? readingLanguage(token) : language;
  const editingReading = !!token && edit.kind !== "surface";
  const [text, setText] = useState(edit.kind === "surface" ? token!.surface :
    edit.kind === "reading" ? token!.morae[edit.mi!].kana : "");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const composing = useRef(false);
  const finished = useRef(false);
  const title = edit.kind === "insert" ? "Add lyrics" : edit.kind === "surface" ? "Written word" :
    lang === "zh" ? "Pinyin" : lang === "ja" ? "Kana or romaji" : "Sung syllable";
  const [pinyin, setPinyin] = useState("");
  useEffect(() => { input.current?.focus({ preventScroll: true }); input.current?.select(); }, []);
  useEffect(() => {
    setPinyin("");
    if (!token || !editingReading || lang !== "zh" || !/[1-5]/.test(text)) return;
    let live = true;
    const timer = setTimeout(() => {
      api.correctReading(token, text).then(t => { if (live) setPinyin(t.reading); }).catch(() => {});
    }, 150);
    return () => { live = false; clearTimeout(timer); };
  }, [text, lang, token, editingReading]);
  const preview = editingReading && lang === "ja" ? readingInput(text, lang) : pinyin;
  const readingHint = lang === "zh" ? "Pinyin" : lang === "ja" ? "Kana or romaji" : "Sung syllable";
  const silencing = edit.kind === "reading" && !text.trim();
  const keys = edit.kind === "insert" ? "Enter to add · Esc to cancel"
    : silencing ? "Enter deletes this syllable and leaves silence · Esc to cancel"
    : "Enter to apply · Tab for next lyric · Esc to cancel";
  useEffect(() => {
    const hint = editingReading ? readingHint : title;
    onFeedback(busy ? "Saving lyrics…" : error || (silencing ? keys : [preview && preview !== text ? preview : hint, keys].join(" · ")));
  }, [onFeedback, busy, error, preview, text, editingReading, readingHint, title, keys, silencing]);

  // Clicking away from an emptied syllable cancels; only Enter or Tab deletes it.
  async function apply(advance: boolean, focusTrack: boolean, blurred = false) {
    if (finished.current || composing.current) return;
    if (!text.trim() && (edit.kind === "insert" || (silencing && blurred))) {
      finished.current = true;
      onClose(focusTrack);
      return;
    }
    finished.current = true;
    setBusy(true);
    try { await onApply(text, advance, focusTrack); }
    catch (err) {
      finished.current = false;
      setBusy(false);
      setError(err instanceof Error ? err.message : String(err));
      input.current?.focus({ preventScroll: true });
    }
  }
  return <input ref={input} aria-label={title} aria-describedby="lyric-edit-status"
    aria-invalid={!!error} aria-busy={busy} value={text} readOnly={busy}
    lang={lang} autoComplete="off" placeholder={editingReading ? readingHint : edit.kind === "insert" ? "Lyrics…" : title}
    onCompositionStart={() => { composing.current = true; }}
    onCompositionEnd={() => { composing.current = false; }}
    onChange={e => { setText(e.target.value); setError(""); }}
    onBlur={() => { void apply(false, false, true); }}
    onKeyDown={e => {
      if (e.nativeEvent.isComposing || composing.current || e.keyCode === 229) return;
      if (e.key === "Escape" && !finished.current) {
        e.preventDefault();
        e.stopPropagation();
        finished.current = true;
        onClose(true);
      } else if (e.key === "Enter" || (e.key === "Tab" && !e.shiftKey && edit.kind !== "insert")) {
        e.preventDefault();
        void apply(e.key === "Tab", true);
      }
    }} />;
}
