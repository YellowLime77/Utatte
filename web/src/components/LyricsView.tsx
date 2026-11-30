import { Fragment, memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { moraText, type Script } from "../notation";
import type { Player } from "../audio";
import type { ViewerEvent, LabelDef, LyricToken } from "../types";

interface Mark {
  ev: ViewerEvent;
  idx: number;
  lab: LabelDef;
}

interface MoraMarks {
  pre: Mark[];
  post: Mark[];
  above: Mark[];
  bars: Mark[];
}

const key = (ti: number, mi: number) => `${ti}:${mi}`;

function useNow(player: Player) {
  const [now, setNow] = useState(0);
  useEffect(() => {
    let raf = 0;
    let last = -1;
    const loop = () => {
      const t = player.time();
      if (t !== last && (!player.playing || Math.abs(t - last) > 0.03)) {
        last = t;
        setNow(t);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [player]);
  return now;
}

function title(m: Mark) {
  const ja = m.lab.name_ja ? ` / ${m.lab.name_ja}` : "";
  const confidence = m.ev.confidence == null ? "" : ` · confidence ${m.ev.confidence.toFixed(2)}`;
  return `${m.lab.name}${ja}\n${m.ev.start.toFixed(2)}–${m.ev.end.toFixed(2)} s${confidence} · ${m.ev.source}`;
}

const MarkSpan = ({ m, selected, onClick }: { m: Mark; selected: boolean; onClick: (m: Mark) => void }) => (
  <span
    className={`mark ${selected ? "selected" : ""} ${m.ev.source === "rules" ? "rule" : ""}`}
    style={{ color: m.lab.color }}
    title={title(m)}
    onClick={(e) => {
      e.stopPropagation();
      onClick(m);
    }}
  >
    {m.lab.symbol}
  </span>
);

interface LineProps {
  tokens: { tok: LyricToken; ti: number }[];
  marks: Map<string, MoraMarks>;
  activeKey: string | null;
  now: number | null;
  kana: Script;
  selectedIdx: number | null;
  onSeek: (t: number) => void;
  onEditReading?: (index: number) => void;
  onMark: (m: Mark) => void;
}

const Line = memo(function Line({
  tokens,
  marks,
  activeKey,
  now,
  kana,
  selectedIdx,
  onSeek,
  onMark,
  onEditReading,
}: LineProps) {
  return (
    <div className={`lyric-line ${activeKey ? "current" : ""}`}>
      {tokens.map(({ tok, ti }) => {
        if (!tok.morae.length)
          return (
            <span key={ti} className="tok plain">
              {tok.surface}
            </span>
          );
        const mandarinOriginal = tok.language === "zh" && kana === "original" && tok.morae.length === 1;
        const english = tok.language === "en" || (!tok.reading && /\p{Script=Latin}/u.test(tok.surface));
        const hasKanji = /\p{Script=Han}/u.test(tok.surface);
        const groupedKanji = (tok.language ?? "ja") === "ja" && hasKanji && tok.morae.length > 1;
        const showSpelling = groupedKanji || (kana === "original" && tok.reading &&
          tok.surface !== tok.morae.map(m => m.kana).join("") && (hasKanji || !!tok.corrected));
        return (
          <span
            key={ti}
            className={`tok ${tok.inserted ? "inserted" : ""} ${tok.heard ? "heard" : ""}`}
            onDoubleClick={() => onEditReading?.(ti)}
            title={tok.inserted ? "Sung but not in the lyrics text: found in the recording. Delete it if it is wrong."
              : tok.heard ? "Reading chosen from the recording" + (onEditReading ? ". Double-click to edit it" : "")
              : onEditReading ? "Double-click to edit this reading" : undefined}
          >
            {showSpelling && (
              <span className={groupedKanji ? "word-spelling kanji-group" : "word-spelling"}>
                {mandarinOriginal ? tok.reading : tok.surface}
              </span>
            )}
            <span className="syllables">
              {tok.morae.map(({ start, end }, mi) => {
                const unitKey = key(ti, mi);
                const mk = marks.get(unitKey);
                const active = unitKey === activeKey;
                const sung = now !== null && end !== null && end <= now;
                const progress =
                  active && now !== null && start !== null && end !== null && end > start
                    ? Math.min(1, Math.max(0, (now - start) / (end - start)))
                    : sung
                      ? 1
                      : 0;
                return (
                  <Fragment key={mi}>
                    {english && mi > 0 && <span className="syllable-divider" aria-hidden="true">·</span>}
                    <span
                      className={`unit ${active ? "active" : ""} ${sung ? "sung" : ""}`}
                      onClick={() => start !== null && onSeek(start)}
                    >
                      <span className="above">
                        {mk?.above.map((m) => (
                          <MarkSpan key={m.idx} m={m} selected={m.idx === selectedIdx} onClick={onMark} />
                        ))}
                      </span>
                      <span className="core">
                        {mk?.pre.map((m) => (
                          <MarkSpan key={m.idx} m={m} selected={m.idx === selectedIdx} onClick={onMark} />
                        ))}
                        <span className="text" style={{ ["--p" as string]: `${progress * 100}%` }}>
                          {mandarinOriginal ? tok.surface : moraText(tok, mi, kana)}
                        </span>
                        {mk?.post.map((m) => (
                          <MarkSpan key={m.idx} m={m} selected={m.idx === selectedIdx} onClick={onMark} />
                        ))}
                      </span>
                      <span className="bars">
                        {start !== null && end !== null && end > start && mk?.bars.map((m) => {
                          const left = Math.max(start, m.ev.start), right = Math.min(end, m.ev.end);
                          if (right <= left) return null;
                          return <span key={m.idx} className={`bar ${m.idx === selectedIdx ? "selected" : ""}`} title={title(m)} style={{
                            background: m.lab.color,
                            marginLeft: `${100 * (left - start) / (end - start)}%`,
                            width: `${100 * (right - left) / (end - start)}%`,
                          }} onClick={(e) => { e.stopPropagation(); onMark(m); }} />;
                        })}
                      </span>
                    </span>
                  </Fragment>
                );
              })}
            </span>
          </span>
        );
      })}
    </div>
  );
});

export function LyricsView({
  tokens,
  events,
  labels,
  player,
  hidden,
  selectedIdx,
  onEditReading,
  onSelect,
  kana,
}: {
  tokens: LyricToken[];
  events: ViewerEvent[];
  labels: Record<string, LabelDef>;
  player: Player;
  hidden: Set<string>;
  selectedIdx: number | null;
  onEditReading?: (index: number) => void;
  onSelect: (idx: number | null) => void;
  kana: Script;
}) {
  const now = useNow(player);
  const marks = useMemo(() => {
    const map = new Map<string, MoraMarks>();
    const get = (k: string) => {
      let v = map.get(k);
      if (!v) map.set(k, (v = { pre: [], post: [], above: [], bars: [] }));
      return v;
    };
    events.forEach((ev, idx) => {
      const lab = labels[ev.label];
      if (!lab || hidden.has(ev.label) || !ev.anchor_mora) return;
      const m: Mark = { ev, idx, lab };
      const a = get(key(ev.anchor_mora[0], ev.anchor_mora[1]));
      if (lab.anchor === "between") {
        // after the syllable the event leaves, or before the first one it reaches
        const unit = tokens[ev.anchor_mora[0]]?.morae[ev.anchor_mora[1]];
        const mid = (ev.start + ev.end) / 2;
        const before = unit?.start != null && unit.end != null && mid < (unit.start + unit.end) / 2;
        (before ? a.pre : a.post).push(m);
      } else if (lab.anchor === "start") a.pre.push(m);
      else if (lab.anchor === "end") a.post.push(m);
      else {
        a.above.push(m);
        for (const [ti, mi] of ev.morae) get(key(ti, mi)).bars.push(m);
      }
    });
    return map;
  }, [events, labels, hidden, tokens]);

  const lines = useMemo(() => {
    const byLine = new Map<number, { tok: LyricToken; ti: number }[]>();
    tokens.forEach((tok, ti) => {
      if (!byLine.has(tok.line)) byLine.set(tok.line, []);
      byLine.get(tok.line)!.push({ tok, ti });
    });
    return [...byLine.entries()].sort((a, b) => a[0] - b[0]);
  }, [tokens]);

  // mora under the playhead
  let activeKey: string | null = null;
  let activeLine: number | null = null;
  outer: for (const [ln, toks] of lines) {
    for (const { tok, ti } of toks) {
      for (let mi = 0; mi < tok.morae.length; mi++) {
        const m = tok.morae[mi];
        if (m.start !== null && m.end !== null && now >= m.start && now < m.end) {
          activeKey = key(ti, mi);
          activeLine = ln;
          break outer;
        }
      }
    }
  }
  const lineRefs = useRef(new Map<number, HTMLDivElement>());
  const lastLine = useRef<number | null>(null);
  const onMark = useCallback(
    (m: Mark) => {
      onSelect(m.idx);
      player.seek(m.ev.start);
    },
    [onSelect, player],
  );
  useEffect(() => {
    if (activeLine !== null && activeLine !== lastLine.current && player.playing) {
      const line = lineRefs.current.get(activeLine);
      const panel = line?.closest<HTMLElement>(".sheet-scroll");
      if (line && panel) {
        const row = line.getBoundingClientRect(),
          bounds = panel.getBoundingClientRect();
        if (row.top < bounds.top || row.bottom > bounds.bottom) {
          panel.scrollBy({ top: row.top - bounds.top - (bounds.height - row.height) / 2, behavior: "smooth" });
        }
      }
    }
    lastLine.current = activeLine;
  }, [activeLine, player.playing]);

  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selectedIdx === null || player.playing) return;
    const mark = root.current?.querySelector<HTMLElement>(".mark.selected, .bar.selected");
    mark?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [selectedIdx, player.playing]);

  if (!tokens.length) return <div className="empty-state">No lyrics. Add lyrics to see techniques marked on the text.</div>;
  return (
    <div className="lyrics-view" ref={root}>
      {lines.map(([ln, toks]) => {
        const times = toks.flatMap(({ tok }) =>
          tok.morae.flatMap((m) => (m.start !== null && m.end !== null ? [m.start, m.end] : [])),
        );
        const lineStart = times.length ? Math.min(...times) : Infinity;
        const lineEnd = times.length ? Math.max(...times) : -Infinity;
        // constant values for lines entirely before/after the playhead keep the memo effective
        const lineNow = now >= lineEnd ? 1e9 : now < lineStart ? null : now;
        return (
          <div
            key={ln}
            ref={(el) => {
              if (el) lineRefs.current.set(ln, el);
            }}
          >
            <Line
              tokens={toks}
              marks={marks}
              activeKey={activeLine === ln ? activeKey : null}
              now={lineNow}
              kana={kana}
              selectedIdx={selectedIdx}
              onSeek={player.seek}
              onEditReading={onEditReading}
              onMark={onMark}
            />
          </div>
        );
      })}
    </div>
  );
}
