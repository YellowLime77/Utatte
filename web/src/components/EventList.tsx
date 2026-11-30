import { useEffect, useMemo, useRef, type CSSProperties } from "react";
import { Check, Play, Trash2, X } from "lucide-react";
import { scriptText, timecode } from "../notation";
import type { LabelDef, LyricToken, Region } from "../types";
import { wordSpan } from "../wordTiming";

export type ReviewOrder = "time" | "low" | "high";
export const searchText = (value: string) => scriptText(value.normalize("NFKC"), "hiragana").toLowerCase().trim();

interface EventRow {
  region: Region;
  label?: LabelDef;
  lyric: string;
  search: string;
}

export function useEventRows(regions: Region[], labels: Record<string, LabelDef>, lyrics: LyricToken[]) {
  const timedWords = useMemo(() => lyrics.flatMap((word, index) => {
    const { start, end } = wordSpan(word);
    return start != null && end != null && end > start ? [{ index, start, end }] : [];
  }).sort((a, b) => a.start - b.start), [lyrics]);

  return useMemo(() => {
    const ordered = [...regions].sort((a, b) => a.start - b.start || a.end - b.end);
    let first = 0;
    return ordered.map(region => {
      while (first < timedWords.length && timedWords[first].end < region.start) first++;
      let from = Infinity, to = -1;
      for (let i = first; i < timedWords.length && timedWords[i].start <= region.end; i++) {
        const word = timedWords[i];
        if (region.start === region.end || (word.end > region.start && word.start < region.end)) {
          from = Math.min(from, word.index);
          to = Math.max(to, word.index);
        }
      }
      // Keep the original spaces and punctuation between overlapping timed words.
      const words = to < 0 ? [] : lyrics.slice(from, to + 1);
      const lyric = words.map((w, i) => (i && w.line !== words[i - 1].line ? " " : "") + w.surface).join("");
      const reading = words.map(w => w.reading || w.surface).join("");
      const label = labels[region.label];
      return { region, label, lyric,
        search: searchText([region.label, label?.name, label?.name_ja, lyric, reading].join(" ")) };
    });
  }, [regions, labels, lyrics, timedWords]);
}

export function visibleEvents(rows: EventRow[], hidden: Set<string>, query: string, order: ReviewOrder) {
  const term = searchText(query);
  const visible = rows.filter(row => !hidden.has(row.region.label) && row.search.includes(term));
  if (order !== "time") visible.sort((a, b) => {
    const left = a.region.confidence, right = b.region.confidence;
    if (left == null) return right == null ? 0 : 1;
    if (right == null) return -1;
    return order === "low" ? left - right : right - left;
  });
  return visible;
}

export function Confidence({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  return <span className="confidence" title={`Detector confidence ${pct}%`}>
    <span className="confidence-bar" aria-hidden="true"><i style={{ width: `${pct}%` }} /></span>{pct}%
  </span>;
}

export function EventList({ rows, selectedId, suggestions, showLyrics, onChoose, onEdit, onPlay, onAccept, onRemove }: {
  rows: EventRow[]; selectedId: string | null; suggestions: boolean; showLyrics: boolean;
  onChoose: (region: Region) => void; onEdit: (id: string) => void;
  onPlay?: (region: Region) => void; onAccept?: (region: Region) => void; onRemove?: (region: Region) => void;
}) {
  const list = useRef<HTMLDivElement>(null);
  const selected = useRef<HTMLTableRowElement>(null);
  useEffect(() => {
    const box = list.current, row = selected.current;
    if (!box || !row) return;
    const bounds = box.getBoundingClientRect();
    const top = bounds.top + (box.querySelector("thead")?.clientHeight ?? 0);
    const rect = row.getBoundingClientRect();
    if (rect.top < top) box.scrollTop += rect.top - top;
    else if (rect.bottom > bounds.bottom) box.scrollTop += rect.bottom - bounds.bottom;
  }, [selectedId, rows]);
  const locate = (region: Region) => {
    onChoose(region);
    list.current?.focus({ preventScroll: true });
  };
  const act = (e: React.MouseEvent, fn: ((region: Region) => void) | undefined, region: Region) => {
    e.stopPropagation();
    fn?.(region);
  };
  return <div className="event-scroll" ref={list} tabIndex={-1} role="region"
    aria-label={suggestions ? "Suggestion results" : "Annotation results"}>
    <table className="event-table">
      <thead><tr><th>Technique</th>{showLyrics && <th className="event-lyric-col">Lyric</th>}
        <th className="num">Start</th><th className="event-duration num">Length</th>
        {suggestions && <th className="num">Confidence</th>}
        <th className="event-actions"><span className="sr-only">Actions</span></th></tr></thead>
      <tbody>{rows.map(({ region: r, label, lyric }) => <tr key={r.id}
        ref={r.id === selectedId ? selected : undefined}
        className={`${r.id === selectedId ? "selected" : ""} ${r.start === r.end ? "needs-range" : ""}`}
        onClick={() => locate(r)} onDoubleClick={() => onEdit(r.id)}>
        <td><button className="event-name" aria-pressed={r.id === selectedId}
          title={`Locate ${label?.name ?? r.label} at ${timecode(r.start, 3)} · double-click to edit timing`}>
          <span aria-hidden="true" className="symbol-box" style={{ "--c": label?.color ?? "#b6c7cd" } as CSSProperties}>
            {label?.symbol || "·"}
          </span>
          <span className="event-title">{label?.name.split(" (")[0] ?? r.label}{lyric && <small>{lyric}</small>}</span>
        </button></td>
        {showLyrics && <td className="event-lyric-col"><span title={lyric} lang="ja">{lyric || "—"}</span></td>}
        <td className="event-time num">{timecode(r.start, 3)}</td>
        <td className="event-duration num">{r.start === r.end ? <span className="needs-range-tag">Needs range</span> : `${Math.round((r.end - r.start) * 1000)} ms`}</td>
        {suggestions && <td className="num">{r.confidence == null ? "—" : <Confidence value={r.confidence} />}</td>}
        <td className="event-actions">
          {onPlay && r.end > r.start && <button className="icon" aria-label="Play" title="Play (P)"
            onClick={e => act(e, onPlay, r)}><Play size={13} /></button>}
          {suggestions && onAccept && r.end > r.start && <button className="icon accept" aria-label="Accept" title="Accept (Enter)"
            onClick={e => act(e, onAccept, r)}><Check size={14} /></button>}
          {onRemove && <button className="icon remove" aria-label={suggestions ? "Reject" : "Delete"}
            title={suggestions ? "Reject (Delete)" : "Delete (Delete)"}
            onClick={e => act(e, onRemove, r)}>{suggestions ? <X size={14} /> : <Trash2 size={13} />}</button>}
        </td>
      </tr>)}</tbody>
    </table>
  </div>;
}
