import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { BookOpen, ChevronLeft, ChevronRight, Rows2, Headphones, Layers3, Pencil, RotateCcw, X } from "lucide-react";
import { decodeProbs } from "../api";
import { playPause, playWithContext, type Player } from "../audio";
import { useKeys, usePreference } from "../hooks";
import { lyricScript, moraText, timecode, type Script } from "../notation";
import { Timeline, type TimelineHandle } from "../timeline/Timeline";
import type { AnalysisData, LabelDef, LyricLanguage, LyricToken, Region, SessionResult, Spectrogram, ViewerEvent } from "../types";
import { Confidence } from "./EventList";
import { ScriptSelect } from "./LyricLanguage";
import { LyricsView } from "./LyricsView";
import { ReadingEditor } from "./ReadingEditor";
import { Transport } from "./Transport";

type Mode = "split" | "lyrics" | "timeline";

interface ViewerProps {
  result: {
    language?: LyricLanguage;
    lyrics: LyricToken[];
    labels: LabelDef[];
    events: ViewerEvent[];
    probs?: SessionResult["probs"];
  };
  duration: number;
  player: Player;
  analysis: AnalysisData | null;
  spec: Spectrogram | null;
  showAnnotationLanes?: boolean;
  sensitivity?: { value: number; onChange: (value: number) => void };
  onCorrectReading?: (index: number, value: string) => Promise<void>;
}

const SOURCE_NAMES: Record<string, string> = { model: "Detector model", rules: "Pitch rules", manual: "Annotation" };
const sourceName = (source: string) =>
  SOURCE_NAMES[source] ?? (source.startsWith("accepted") ? "Accepted suggestion" : source);

export function RecordingViewer({
  result, duration, player, analysis, spec, showAnnotationLanes, sensitivity, onCorrectReading,
}: ViewerProps) {
  const tl = useRef<TimelineHandle>(null);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [selected, setSelected] = useState<number | null>(null);
  const [selection, setSelection] = useState<[number, number] | null>(null);
  const [preferredScript, setScript] = usePreference<Script>("utatte.viewer.script", "original");
  const [mode, setMode] = usePreference<Mode>("utatte.viewer.mode", "split");
  const [layers, setLayers] = usePreference("utatte.viewer.layers", { spec: true, pitch: true, notes: false });
  const [reading, setReading] = useState(false);
  const [readingIndex, setReadingIndex] = useState(0);
  const [showProbs, setShowProbs] = useState(false);
  const [showAbsent, setShowAbsent] = useState(false);
  const language = result.language ?? "ja";
  const script = lyricScript(preferredScript, language);
  const openReading = (i: number) => {
    setReadingIndex(i);
    setReading(true);
    if (mode === "timeline") setMode("split");
  };
  const labels: Record<string, LabelDef> = useMemo(
    () => Object.fromEntries(result.labels.map((l) => [l.id, l])),
    [result],
  );
  const regions: Region[] = useMemo(() => result.events.map((e, i) => ({ ...e, id: String(i) })), [result.events]);
  const probs = useMemo(() => {
    if (!result.probs || !showProbs) return null;
    return {
      labels: result.probs.labels,
      data: decodeProbs(result.probs.b64, result.probs.labels.length, result.probs.frames),
    };
  }, [result, showProbs]);
  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const e of result.events) c[e.label] = (c[e.label] ?? 0) + 1;
    return c;
  }, [result]);
  // Techniques that occur come first; the rest stay available to toggle.
  const legend = useMemo(
    () => [...result.labels].sort((a, b) => Number(!counts[a.id]) - Number(!counts[b.id])),
    [result.labels, counts],
  );
  const order = useMemo(
    () => result.events.map((e, i) => ({ e, i })).filter(({ e }) => !hidden.has(e.label) && labels[e.label])
      .sort((a, b) => a.e.start - b.e.start || a.e.end - b.e.end).map(({ i }) => i),
    [result.events, hidden, labels],
  );
  const position = selected === null ? -1 : order.indexOf(selected);
  useEffect(() => {
    if (selected !== null && !order.includes(selected)) setSelected(null);
  }, [order, selected]);
  useEffect(() => {
    if (selected !== null && selected >= result.events.length) setSelected(null);
  }, [result.events.length, selected]);

  const choose = (i: number | null, seek = true) => {
    setSelected(i);
    if (i === null) return;
    const ev = result.events[i];
    if (seek) player.seek(ev.start);
    tl.current?.centerOn((ev.start + ev.end) / 2);
  };
  const step = (direction: number) => {
    if (!order.length) return;
    const next = position < 0
      ? direction > 0
        ? order.find((i) => result.events[i].start >= player.time() - 0.01) ?? order[0]
        : [...order].reverse().find((i) => result.events[i].start < player.time()) ?? order.at(-1)!
      : order[Math.min(order.length - 1, Math.max(0, position + direction))];
    choose(next);
  };
  const playEvent = (ev: ViewerEvent) => player.playRange(ev.start, ev.end);
  const selEventRange: [number, number] | null =
    selected !== null && result.events[selected] ? [result.events[selected].start, result.events[selected].end] : null;
  // What Space and the Play button play: exactly the selected range or technique.
  const playable = selection ?? (selEventRange && selEventRange[1] > selEventRange[0] ? selEventRange : null);

  useKeys((ev) => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      playPause(player, playable, ev.shiftKey);
    } else if (ev.key === "ArrowLeft") player.seek(player.time() - (ev.shiftKey ? 0.1 : 2));
    else if (ev.key === "ArrowRight") player.seek(player.time() + (ev.shiftKey ? 0.1 : 2));
    else if (ev.key === "]" || ev.key === "[" || ev.key.toLowerCase() === "n" || ev.key.toLowerCase() === "b") {
      ev.preventDefault();
      step(ev.key === "]" || ev.key.toLowerCase() === "n" ? 1 : -1);
    } else if (ev.shiftKey && ev.key.toLowerCase() === "f") tl.current?.fit();
    else if (ev.key.toLowerCase() === "g") tl.current?.zoomBy(1 / 1.5);
    else if (ev.key.toLowerCase() === "h") tl.current?.zoomBy(1.5);
    else if (ev.key.toLowerCase() === "p") {
      if (playable) playWithContext(player, playable);
    } else if (ev.key.toLowerCase() === "l") player.setLoop(player.loop ? null : selection);
    else if (ev.key === "+" || ev.key === "=") tl.current?.zoomBy(1.5);
    else if (ev.key === "-") tl.current?.zoomBy(1 / 1.5);
    else if (ev.key === "0") tl.current?.fit();
    else if (ev.key === "Home") player.seek(0);
    else if (ev.key === "1" || ev.key === "2" || ev.key === "3") setMode((["split", "lyrics", "timeline"] as const)[+ev.key - 1]);
    else if (ev.key === "Escape") {
      setSelection(null);
      setSelected(null);
    }
  });

  const toggleLabel = (id: string) =>
    setHidden((h) => {
      const n = new Set(h);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });
  const solo = (id: string) => setHidden(new Set(result.labels.map((l) => l.id).filter((x) => x !== id)));

  const selEvent = selected !== null ? result.events[selected] : null;
  const selLabel = selEvent ? labels[selEvent.label] : null;
  const selLyric = selEvent
    ? selEvent.morae
      .map(([ti, mi]) => (result.lyrics[ti]?.morae[mi] ? moraText(result.lyrics[ti], mi, script) : ""))
      .join("")
    : "";
  const hasLyrics = result.lyrics.some((t) => t.morae.length || t.surface.trim());

  return (
    <div className="viewer">
      <Transport player={player} selection={playable} onZoom={(f) => tl.current?.zoomBy(f)} onFit={() => tl.current?.fit()}>
        <div className="segmented view-switch" role="group" aria-label="Layout">
          {(
            [
              ["split", Rows2, "Both", "Timeline and lyric sheet (1)"],
              ["lyrics", BookOpen, "Lyric sheet", "Lyric sheet only (2)"],
              ["timeline", Layers3, "Timeline", "Timeline only (3)"],
            ] as const
          ).map(([value, Icon, name, tip]) => (
            <button key={value} className={mode === value ? "chosen" : ""} aria-pressed={mode === value} title={tip} onClick={() => setMode(value)}>
              <Icon size={14} />
              <span>{name}</span>
            </button>
          ))}
        </div>
      </Transport>
      <div className="viewer-body">
        <div className={`viewer-main mode-${mode}`}>
          {mode !== "lyrics" && (
            <div className="viewer-timeline">
              <Timeline
                onEditReading={onCorrectReading ? openReading : undefined}
                ref={tl}
                duration={duration}
                analysis={analysis}
                spectrogram={spec}
                player={player}
                labels={result.labels}
                regions={regions}
                lyrics={result.lyrics}
                probs={probs}
                editable={false}
                selection={selection}
                onSelection={setSelection}
                selectedId={selected !== null ? String(selected) : null}
                onSelect={(id) => setSelected(id === null ? null : Number(id))}
                hidden={hidden}
                specHeight={mode === "split" ? 170 : 260}
                showSpec={layers.spec}
                showPitch={layers.pitch}
                showNotes={layers.notes}
                trackMode={showProbs ? "all" : showAnnotationLanes || mode === "timeline" ? "used" : "off"}
                initialTime={result.lyrics.find((t) => t.start != null)?.start ?? regions[0]?.start ?? 0}
                script={script}
              />
            </div>
          )}
          {mode !== "timeline" && (
            <section className="sheet" aria-label="Lyric sheet">
              <div className="sheet-toolbar">
                <h2>Lyric sheet</h2>
                <span className="hint">Click a syllable to play from it · click a symbol for details</span>
                <span className="grow" />
                <ScriptSelect language={language} value={script} onChange={setScript} />
                {onCorrectReading && (
                  <button
                    className={reading ? "chosen" : "ghost-button"}
                    onClick={() => setReading(!reading)}
                    aria-pressed={reading}
                    title="Correct how a word is read (also: double-click a word)"
                  >
                    <Pencil size={14} /> Edit readings
                  </button>
                )}
              </div>
              {onCorrectReading && reading && (
                <div className="reading-panel">
                  <ReadingEditor
                    key={readingIndex}
                    initialIndex={readingIndex}
                    tokens={result.lyrics}
                    onHear={player.playRange}
                    onApply={onCorrectReading}
                  />
                  <button className="icon" aria-label="Close reading editor" onClick={() => setReading(false)}>
                    <X size={15} />
                  </button>
                </div>
              )}
              <div className="sheet-scroll">
                {hasLyrics ? (
                  <LyricsView
                    onEditReading={onCorrectReading ? openReading : undefined}
                    tokens={result.lyrics}
                    events={result.events}
                    labels={labels}
                    player={player}
                    hidden={hidden}
                    selectedIdx={selected}
                    onSelect={(i) => choose(i, false)}
                    kana={script}
                  />
                ) : (
                  <div className="empty-state">
                    <BookOpen size={20} />
                    <h3>No lyrics for this recording</h3>
                    <p>Add lyrics and re-run the analysis to see each technique on its sung syllable.</p>
                  </div>
                )}
              </div>
            </section>
          )}
        </div>
        <aside className="viewer-rail" aria-label="Techniques and details">
          {selEvent && selLabel ? (
            <section className="rail-section rail-selected" style={{ "--c": selLabel.color } as CSSProperties}>
              <div className="rail-selected-head">
                <span className="symbol-box" aria-hidden="true">{selLabel.symbol}</span>
                <div>
                  <strong>{selLabel.name.split(" (")[0]}</strong>
                  {selLabel.name_ja && <small lang="ja">{selLabel.name_ja}</small>}
                </div>
                <button className="icon" aria-label="Clear selection" title="Clear (Esc)" onClick={() => setSelected(null)}>
                  <X size={15} />
                </button>
              </div>
              {selLyric && <p className="rail-lyric" lang={language}>{selLyric}</p>}
              <dl className="facts">
                <div>
                  <dt>Time</dt>
                  <dd className="num">{timecode(selEvent.start)} – {timecode(selEvent.end)}</dd>
                </div>
                <div>
                  <dt>Length</dt>
                  <dd className="num">{Math.round((selEvent.end - selEvent.start) * 1000)} ms</dd>
                </div>
                {selEvent.confidence != null && (
                  <div>
                    <dt>Confidence</dt>
                    <dd><Confidence value={selEvent.confidence} /></dd>
                  </div>
                )}
                <div>
                  <dt>Source</dt>
                  <dd>{sourceName(selEvent.source)}</dd>
                </div>
              </dl>
              {selLabel.description && <p className="hint">{selLabel.description}</p>}
              <div className="rail-nav">
                <button className="icon" aria-label="Previous technique" title="Previous (B)" disabled={position <= 0} onClick={() => step(-1)}>
                  <ChevronLeft size={16} />
                </button>
                <button className="primary" onClick={() => playEvent(selEvent)} title="Play exactly this technique (Space) · P adds 0.3 s either side">
                  <Headphones size={14} /> Play
                </button>
                <button className="icon" aria-label="Next technique" title="Next (N)" disabled={position >= order.length - 1} onClick={() => step(1)}>
                  <ChevronRight size={16} />
                </button>
                <span className="rail-count num">{position + 1} of {order.length}</span>
              </div>
            </section>
          ) : (
            <section className="rail-section rail-tip">
              <p>
                {order.length
                  ? <>Click a symbol on the lyrics or timeline for details. <kbd>N</kbd> <kbd>B</kbd> step through techniques in time order; Space plays the selected one.</>
                  : result.events.length
                    ? "Every technique is hidden. Turn some back on below."
                    : "No techniques were found in this recording."}
              </p>
              {order.length > 0 && (
                <button onClick={() => step(1)}>
                  <ChevronRight size={14} /> First technique after the playhead
                </button>
              )}
            </section>
          )}
          <section className="rail-section">
            <div className="rail-head">
              <h3>Techniques</h3>
              <span className="grow" />
              {hidden.size > 0 ? (
                <button className="link-button" onClick={() => setHidden(new Set())}>Show all</button>
              ) : (
                <button className="link-button" onClick={() => setHidden(new Set(result.labels.map((l) => l.id)))}>Hide all</button>
              )}
            </div>
            <ul className="legend-list">
              {legend.filter((l) => showAbsent || counts[l.id]).map((l) => (
                <li key={l.id} className={`${hidden.has(l.id) ? "off" : ""} ${counts[l.id] ? "" : "absent"}`} style={{ "--c": l.color } as CSSProperties}>
                  <button
                    className="legend-toggle"
                    aria-pressed={!hidden.has(l.id)}
                    title={[l.description, hidden.has(l.id) ? "Click to show" : "Click to hide"].filter(Boolean).join(" · ")}
                    onClick={() => toggleLabel(l.id)}
                  >
                    <span className="legend-symbol" aria-hidden="true">{l.symbol}</span>
                    <span className="legend-name">
                      {l.name.split(" (")[0]}
                      {l.name_ja && <small lang="ja">{l.name_ja}</small>}
                    </span>
                    <span className="legend-count num">{counts[l.id] ?? 0}</span>
                  </button>
                  {counts[l.id] ? (
                    <button className="legend-solo" title={`Show only ${l.name}`} onClick={() => solo(l.id)}>Only</button>
                  ) : null}
                </li>
              ))}
            </ul>
            {legend.some((l) => !counts[l.id]) && (
              <button className="link-button" onClick={() => setShowAbsent(!showAbsent)} aria-expanded={showAbsent}>
                {showAbsent
                  ? "Hide techniques not found"
                  : `${legend.filter((l) => !counts[l.id]).length} more not found in this recording`}
              </button>
            )}
            <p className="hint legend-key">
              Symbols sit before the syllable for onsets, after it for releases and above it for whole notes. Bars under the
              text mark voice qualities and longer spans.
            </p>
          </section>
          {(sensitivity || result.probs) && (
            <section className="rail-section">
              <h3>Detection</h3>
              {sensitivity && (
                <label className="field sensitivity">
                  <span className="field-row">
                    Sensitivity
                    <output>{sensitivity.value === 0 ? "Default" : `${sensitivity.value > 0 ? "+" : ""}${sensitivity.value.toFixed(2)}`}</output>
                  </span>
                  <input
                    type="range"
                    min={-0.3}
                    max={0.3}
                    step={0.05}
                    value={sensitivity.value}
                    onChange={(e) => sensitivity.onChange(Number(e.target.value))}
                  />
                  <span className="range-ends"><span>Fewer, surer</span><span>More</span></span>
                </label>
              )}
              {sensitivity && sensitivity.value !== 0 && (
                <button className="link-button" onClick={() => sensitivity.onChange(0)}>
                  <RotateCcw size={12} /> Reset to the model’s thresholds
                </button>
              )}
              {result.probs && (
                <label className="switch-row">
                  Probability lanes
                  <input type="checkbox" checked={showProbs} onChange={(e) => setShowProbs(e.target.checked)} />
                </label>
              )}
            </section>
          )}
          {mode !== "lyrics" && (
            <section className="rail-section">
              <h3>Timeline layers</h3>
              {(
                [
                  ["spec", "Spectrogram"],
                  ["pitch", "Pitch contour"],
                  ["notes", "Note guides"],
                ] as const
              ).map(([k, name]) => (
                <label className="switch-row" key={k}>
                  {name}
                  <input type="checkbox" checked={layers[k]} onChange={(e) => setLayers({ ...layers, [k]: e.target.checked })} />
                </label>
              ))}
              <p className="hint">Wheel scrolls pitch · Shift+wheel pans · Ctrl+wheel zooms</p>
            </section>
          )}
        </aside>
      </div>
    </div>
  );
}
