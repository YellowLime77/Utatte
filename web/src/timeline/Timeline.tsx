import { forwardRef, useCallback, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { Player } from "../audio";
import type { AnalysisData, LabelDef, LyricToken, Region, Spectrogram } from "../types";
import { flattenMorae, timecode, type Script } from "../notation";
import { lyricCutTime, type LyricEdit, type LyricInterval, type Range } from "../lyricEdits";
import { wordSpan } from "../wordTiming";
import { drawOverlays, layerContours } from "./Overlays";
import { Overview } from "./Overview";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { buildLut } from "./colormap";

export interface TimelineHandle {
  focus: () => void;
  zoomBy: (f: number) => void;
  fit: () => void;
  fitRange: (start: number, end: number) => void;
  view: () => { t0: number; t1: number };
  centerOn: (t: number) => void;
}

export interface TimelineProps {
  duration: number;
  tool?: "select" | "draw" | "knife" | "erase" | "pan";
  activeLabel?: string;
  trackMode?: "used" | "all" | "off";
  follow?: boolean;
  initialTime?: number;
  script?: Script;
  analysis: AnalysisData | null;
  spectrogram: Spectrogram | null;
  player: Player;
  labels: LabelDef[];
  regions: Region[];
  suggestions?: Region[];
  lyrics?: LyricToken[];
  probs?: { labels: string[]; data: Float32Array[] } | null;
  editable: boolean;
  selection: [number, number] | null;
  inPoint?: number | null;
  onSelection: (s: [number, number] | null) => void;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  onCreate?: (label: string, start: number, end: number) => void;
  onChange?: (id: string, start: number, end: number, done: boolean) => void;
  onEditReading?: (index: number) => void;
  onEditRegion?: (id: string) => void;
  onPickLyric?: (interval: LyricInterval, extend: boolean, toggle: boolean) => void;
  pickedRanges?: Range[];
  inlineEdit?: LyricEdit | null;
  inlineEditor?: ReactNode;
  onInlineEdit?: (edit: LyricEdit) => void;
  onCutLyric?: (unit: LyricInterval, from: number, to: number) => void;
  /** Erase tool: delete an annotation or suggestion. */
  onEraseRegion?: (id: string) => void;
  /** Erase tool: delete a word or syllable, leaving silence. */
  onEraseLyric?: (unit: LyricInterval) => void;
  onCancelEdit?: () => void;
  onLyricsChange?: (tokens: LyricToken[]) => void;
  reviewRange?: [number, number] | null;
  specHeight?: number;
  showSpec?: boolean;
  showPitch?: boolean;
  showNotes?: boolean;
  contrast?: number;
  hidden?: Set<string>;
}

const RULER_H = 28;
const WAVE_H = 62;
const LYR_H = 46;
const LANE_H = 25;
const OVERVIEW_H = 30;
const PAGER_H = 26;
const TILE = 2048;
const FR = 100;
const EDGE_PX = 6;
const NO_REGIONS: Region[] = [];

type Drag =
  | { kind: "knife"; unit: LyricInterval; source: LyricToken[]; x0: number; start: number }
  | { kind: "stamp"; label: string; s: number; e: number }
  | { kind: "scrub"; x0: number; t0: number; moved: boolean; gap?: Range; wordInGap?: boolean }
  | { kind: "create"; label: string; t0: number; t1: number }
  | { kind: "move"; id: string; x0: number; grab: number; len: number; s: number; e: number; moved: boolean }
  | { kind: "resize"; id: string; side: "l" | "r"; s: number; e: number }
  | { kind: "mora"; idx: number; side: "start" | "end"; linked: boolean; tokens: LyricToken[]; source: LyricToken[]; x0: number; moved: boolean }
  | { kind: "pan"; x0: number; t0: number };

function niceStep(secPerPx: number): number {
  const target = secPerPx * 90;
  const steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120];
  return steps.find((s) => s >= target) ?? 300;
}

function fmtTime(t: number, step: number): string {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  const dec = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  return `${m}:${s.toFixed(dec).padStart(dec ? 3 + dec : 2, "0")}`;
}

// Keep narrow events readable at their natural font size. Full text is also
// available on hover and in the word editor.
function drawLyric(ctx: CanvasRenderingContext2D, text: string, left: number, right: number, y: number) {
  const room = right - left - 4;
  if (room < 5 || !text) return;
  const measured = ctx.measureText(text).width;
  if (measured <= room || (text.length === 1 && measured * 0.68 <= room)) {
    ctx.fillText(text, (left + right) / 2, y, room);
  } else if (room >= ctx.measureText("…").width) {
    let short = "";
    for (const letter of text) {
      if (ctx.measureText(short + letter + "…").width > room) break;
      short += letter;
    }
    ctx.fillText(short + "…", (left + right) / 2, y);
  }
}

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
export const midiName = (m: number) =>
  `${NOTE_NAMES[((Math.round(m) % 12) + 12) % 12]}${Math.floor(Math.round(m) / 12) - 1}`;

export const Timeline = forwardRef<TimelineHandle, TimelineProps>(function Timeline(props, ref) {
  const {
    duration,
    analysis,
    spectrogram,
    player,
    labels,
    regions,
    suggestions = NO_REGIONS,
    lyrics,
    probs,
    editable,
    selection,
    inPoint = null,
    onSelection,
    selectedId,
    onSelect,
    onCreate,
    onChange,
    onLyricsChange,
    reviewRange,
    specHeight = 260,
    initialTime = 0,
    tool = "select",
    activeLabel,
    trackMode = "all",
    follow = true,
    script = "original",
    showSpec = true,
    showPitch = true,
    showNotes = true,
    contrast = 1,
    hidden,
  } = props;
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const editorRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [availableHeight, setAvailableHeight] = useState(0);
  const [lanePage, setLanePage] = useState(0);
  const GUTTER = width < 520 ? 76 : 116;
  const view = useRef({ t0: 0, pps: 100 });
  const pitch = useRef({ lo: 40, hi: 84 });
  const fittedPitch = useRef(pitch.current);
  const laneScroll = useRef(0);
  const dirty = useRef(true);
  const drag = useRef<Drag | null>(null);
  const boundary = useRef<{ time: number; side: "start" | "end" | "cut" | "rest"; other?: number } | null>(null);
  const touches = useRef(new Map<number, { x: number; y: number }>());
  const pinch = useRef<{ distance: number; pps: number; anchor: number } | null>(null);
  const tempRegion = useRef<{ label: string; s: number; e: number } | null>(null);
  const lastPlayhead = useRef(-1);
  const [cursor, setCursor] = useState("default");
  useEffect(() => {
    boundary.current = null;
    if (drag.current?.kind === "knife" || (drag.current?.kind === "scrub" && drag.current.gap)) drag.current = null;
    dirty.current = true;
  }, [tool, lyrics, props.inlineEdit]);

  const visible = useMemo(() => labels.filter((l) => !hidden?.has(l.id)), [labels, hidden]);
  const marks = useMemo(() => {
    const byId = new Map(visible.map((l) => [l.id, l]));
    const make = (list: Region[], suggestion: boolean) =>
      list.flatMap((region) => {
        const label = byId.get(region.label);
        return label ? [{ region, label, suggestion }] : [];
      });
    return layerContours([...make(suggestions, true), ...make(regions, false)]);
  }, [visible, regions, suggestions]);
  const allLanes = useMemo(() => {
    const used = new Set(marks.map((m) => m.region.label));
    return trackMode === "off"
      ? []
      : visible.filter((l) => trackMode === "all" || used.has(l.id) || l.id === activeLabel);
  }, [visible, marks, activeLabel, trackMode]);
  const morae = useMemo(() => flattenMorae(lyrics, script), [lyrics, script]);
  const hasLyrics = morae.length > 0 || editable;

  const layout = useMemo(() => {
    const waveTop = RULER_H;
    const lyrH = hasLyrics ? LYR_H : 0;
    const hasSpectrum = showSpec || showPitch;
    let waveH = WAVE_H, specH = hasSpectrum ? specHeight : 0;
    let capacity = Math.max(1, allLanes.length);
    let height = waveTop + waveH + specH + lyrH + allLanes.length * LANE_H + 6;
    if (availableHeight > 0 && (editable || height + OVERVIEW_H > availableHeight)) {
      height = Math.max(1, availableHeight - OVERVIEW_H);
      const remaining = Math.max(0, height - waveTop - lyrH);
      const signalMinimum = Math.min(WAVE_H, remaining * 0.25) +
        (hasSpectrum ? Math.min(specHeight, remaining * 0.45) : 0);
      if (allLanes.length > 1 && allLanes.length * LANE_H > remaining - signalMinimum) {
        height = Math.max(1, height - PAGER_H);
        capacity = Math.max(1, Math.floor((remaining - signalMinimum - PAGER_H) / LANE_H));
      }
      const signal = Math.max(2, height - waveTop - lyrH - Math.min(capacity, allLanes.length) * LANE_H);
      waveH = hasSpectrum ? Math.max(1, Math.round(signal * WAVE_H / (specHeight + WAVE_H))) : signal;
      specH = hasSpectrum ? signal - waveH : 0;
    }
    const specTop = waveTop + waveH;
    const lyrTop = specTop + specH;
    const laneTop = lyrTop + lyrH;
    return { specTop, specH, waveTop, waveH, lyrTop, lyrH, laneTop, height, capacity };
  }, [specHeight, showSpec, showPitch, hasLyrics, allLanes.length, availableHeight, editable]);
  const pages = Math.max(1, Math.ceil(allLanes.length / layout.capacity));
  const page = Math.min(lanePage, pages - 1);
  const lanes = useMemo(() => allLanes.slice(page * layout.capacity, (page + 1) * layout.capacity),
    [allLanes, page, layout.capacity]);
  const selectedLabel = marks.find(m => m.region.id === selectedId)?.label.id;
  const selectedLane = allLanes.findIndex(l => l.id === selectedLabel);
  useEffect(() => {
    if (selectedLane >= 0) setLanePage(Math.floor(selectedLane / layout.capacity));
  }, [selectedLane, selectedId, layout.capacity]);

  // ---------------------------------------------------------------- spectrogram tiles
  const tiles = useMemo(() => {
    if (!spectrogram) return [] as HTMLCanvasElement[];
    const { bins, frames, data } = spectrogram;
    const lut = buildLut(1 / Math.max(0.2, contrast), 0.08);
    const out: HTMLCanvasElement[] = [];
    for (let f0 = 0; f0 < frames; f0 += TILE) {
      const w = Math.min(TILE, frames - f0);
      const c = document.createElement("canvas");
      c.width = w;
      c.height = bins;
      const ctx = c.getContext("2d")!;
      const img = ctx.createImageData(w, bins);
      for (let b = 0; b < bins; b++) {
        const row = (bins - 1 - b) * w;
        const src = b * frames + f0;
        for (let x = 0; x < w; x++) {
          const v = data[src + x];
          const o = (row + x) * 4;
          img.data[o] = lut[3 * v];
          img.data[o + 1] = lut[3 * v + 1];
          img.data[o + 2] = lut[3 * v + 2];
          img.data[o + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      out.push(c);
    }
    return out;
  }, [spectrogram, contrast]);

  // fit pitch range to the sung range when analysis arrives
  useEffect(() => {
    if (!analysis) return;
    const v = analysis.midi.filter((m): m is number => m !== null).sort((a, b) => a - b);
    if (v.length) {
      const lo = v[Math.floor(v.length * 0.01)];
      const hi = v[Math.floor(v.length * 0.99)];
      fittedPitch.current = { lo: Math.floor(lo - 7), hi: Math.ceil(hi + 9) };
      pitch.current = { ...fittedPitch.current };
    }
    dirty.current = true;
  }, [analysis]);

  // ---------------------------------------------------------------- sizing & view
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const measure = () => {
      setWidth(el.clientWidth);
      setAvailableHeight(editable ? el.clientHeight : Math.round(window.innerHeight * 0.62));
      dirty.current = true;
    };
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    window.addEventListener("resize", measure);
    measure();
    return () => { ro.disconnect(); window.removeEventListener("resize", measure); };
  }, [editable]);

  const plotW = Math.max(50, width - GUTTER);
  const clampView = useCallback(() => {
    boundary.current = null;
    const v = view.current;
    const minPps = plotW / Math.max(duration, 0.5);
    v.pps = Math.min(4000, Math.max(minPps, v.pps));
    const span = plotW / v.pps;
    v.t0 = Math.max(0, Math.min(v.t0, Math.max(0, duration - span)));
  }, [plotW, duration]);

  const fit = useCallback(() => {
    view.current = { t0: 0, pps: plotW / Math.max(duration, 0.5) };
    clampView();
    dirty.current = true;
  }, [plotW, duration, clampView]);

  const initialSeek = useRef(false);
  useEffect(() => {
    if (player.ready && duration > 0 && !initialSeek.current) {
      initialSeek.current = true;
      if (duration > 30 && initialTime > 0) player.seek(Math.max(0, initialTime - 0.5));
    }
  }, [player.ready, player.seek, duration, initialTime]);
  const initialFit = useRef(false);
  useEffect(() => {
    if (duration > 0 && !initialFit.current && width > 0) {
      initialFit.current = true;
      view.current = {
        t0: duration <= 30 ? 0 : Math.max(0, initialTime - 1.5),
        pps: duration <= 30 ? plotW / duration : Math.max(plotW / duration, Math.min(160, plotW / 12)),
      };
    }
    clampView();
    dirty.current = true;
  }, [duration, plotW, clampView, width, initialTime]);

  useImperativeHandle(
    ref,
    () => ({
      focus: () => canvasRef.current?.focus({ preventScroll: true }),
      zoomBy: (f: number) => {
        const v = view.current;
        const centre = v.t0 + plotW / v.pps / 2;
        v.pps *= f;
        clampView();
        v.t0 = centre - plotW / v.pps / 2;
        clampView();
        dirty.current = true;
      },
      fit,
      fitRange: (start, end) => {
        const padding = Math.max(0.04, (end - start) * 0.12);
        view.current.pps = plotW / (end - start + 2 * padding);
        clampView();
        view.current.t0 = (start + end - plotW / view.current.pps) / 2;
        clampView();
        dirty.current = true;
      },
      view: () => ({ t0: view.current.t0, t1: view.current.t0 + plotW / view.current.pps }),
      centerOn: (t: number) => {
        view.current.t0 = t - plotW / view.current.pps / 2;
        clampView();
        dirty.current = true;
      },
    }),
    [plotW, clampView, fit],
  );

  useEffect(() => {
    dirty.current = true;
  }, [
    tool,
    follow,
    activeLabel,
    marks,
    script,
    regions,
    suggestions,
    lyrics,
    selection,
    props.pickedRanges,
    props.inlineEdit,
    inPoint,
    selectedId,
    labels,
    hidden,
    tiles,
    probs,
    layout,
    lanes,
    showNotes,
    showPitch,
    showSpec,
    reviewRange,
    player.peaks,
  ]);

  const tToX = (t: number) => GUTTER + (t - view.current.t0) * view.current.pps;
  const xToT = (x: number) => view.current.t0 + (x - GUTTER) / view.current.pps;

  const positionInlineEditor = useCallback(() => {
    const edit = props.inlineEdit, editor = editorRef.current;
    if (!edit || !editor) return;
    const { t0, pps } = view.current;
    const left = Math.max(GUTTER, GUTTER + (edit.start - t0) * pps);
    const right = Math.min(width, GUTTER + (edit.end - t0) * pps);
    editor.hidden = right < GUTTER || left >= width;
    const fieldWidth = Math.min(plotW, Math.max(64, right - left));
    editor.style.width = fieldWidth + "px";
    editor.style.left = Math.max(GUTTER, Math.min(width - fieldWidth, left)) + "px";
    editor.style.top = layout.lyrTop + (edit.kind === "surface" ? 0 : 18) + "px";
    editor.style.height = (edit.kind === "surface" ? 18 : layout.lyrH - 20) + "px";
  }, [props.inlineEdit, width, plotW, GUTTER, layout]);
  useLayoutEffect(positionInlineEditor, [positionInlineEditor]);

  // ---------------------------------------------------------------- drawing
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const H = layout.height;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(H * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${H}px`;
    }
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, H);
    ctx.fillStyle = "#12141a";
    ctx.fillRect(0, 0, width, H);
    const { t0, pps } = view.current;
    const t1 = t0 + plotW / pps;
    const { specTop, specH, waveTop, waveH, lyrTop, lyrH, laneTop } = layout;
    positionInlineEditor();

    ctx.save();
    ctx.beginPath();
    ctx.rect(GUTTER, 0, plotW, H);
    ctx.clip();

    // spectrogram
    const { lo, hi } = pitch.current;
    const yOfMidi = (m: number) => specTop + ((hi - m) / (hi - lo)) * specH;
    if (specH > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(GUTTER, specTop, plotW, specH);
      ctx.clip();
      ctx.fillStyle = "#07080b";
      ctx.fillRect(GUTTER, specTop, plotW, specH);
      if (showSpec && spectrogram && analysis && tiles.length) {
        const bps = analysis.spec.bins_per_semitone;
        const bins = spectrogram.bins;
        const bHi = Math.min(bins, (hi - analysis.spec.midi_lo) * bps);
        const bLo = Math.max(0, (lo - analysis.spec.midi_lo) * bps);
        const syTop = bins - bHi;
        const sh = bHi - bLo;
        const yTop = yOfMidi(analysis.spec.midi_lo + bHi / bps);
        const yBot = yOfMidi(analysis.spec.midi_lo + bLo / bps);
        const fA = Math.max(0, Math.floor(t0 * FR) - 1);
        const fB = Math.min(spectrogram.frames, Math.ceil(t1 * FR) + 1);
        ctx.globalAlpha = 0.73;
        ctx.imageSmoothingEnabled = pps > 60;
        for (let k = Math.floor(fA / TILE); k * TILE < fB; k++) {
          const tile = tiles[k];
          if (!tile) continue;
          const a = Math.max(fA, k * TILE);
          const b = Math.min(fB, k * TILE + tile.width);
          if (b <= a || sh <= 0) continue;
          ctx.drawImage(
            tile,
            a - k * TILE,
            syTop,
            b - a,
            sh,
            tToX((a - 0.5) / FR),
            yTop,
            ((b - a) / FR) * pps,
            yBot - yTop,
          );
        }
      }
      ctx.globalAlpha = 1;
      // semitone grid
      ctx.lineWidth = 1;
      for (let m = Math.ceil(lo); m <= hi; m++) {
        const y = Math.round(yOfMidi(m)) + 0.5;
        ctx.strokeStyle = m % 12 === 0 ? "rgba(255,255,255,0.22)" : "rgba(255,255,255,0.06)";
        if (m % 12 === 0 || hi - lo < 40) {
          ctx.beginPath();
          ctx.moveTo(GUTTER, y);
          ctx.lineTo(width, y);
          ctx.stroke();
        }
      }
      if (analysis && showNotes) {
        for (const n of analysis.notes) {
          const x0 = tToX(n.start / FR);
          const x1 = tToX(n.end / FR);
          if (x1 < GUTTER || x0 > width) continue;
          const y = yOfMidi(n.pitch);
          ctx.fillStyle = "rgba(120, 220, 255, 0.16)";
          ctx.strokeStyle = "rgba(120, 220, 255, 0.45)";
          const hh = Math.max(4, (specH / (hi - lo)) * 0.8);
          ctx.beginPath();
          ctx.roundRect(x0, y - hh / 2, x1 - x0, hh, 3);
          ctx.fill();
          ctx.stroke();
        }
      }
      if (analysis && showPitch) {
        const fA = Math.max(0, Math.floor(t0 * FR) - 1);
        const fB = Math.min(analysis.midi.length, Math.ceil(t1 * FR) + 2);
        for (const pass of [0, 1]) {
          ctx.beginPath();
          let pen = false;
          for (let f = fA; f < fB; f++) {
            const m = analysis.midi[f];
            if (m === null) {
              pen = false;
              continue;
            }
            const x = tToX(f / FR);
            const y = yOfMidi(m);
            if (!pen) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
            pen = true;
          }
          ctx.lineJoin = "round";
          ctx.strokeStyle = pass === 0 ? "rgba(0,0,0,0.7)" : "#7df9ff";
          ctx.lineWidth = pass === 0 ? 4 : 2;
          ctx.stroke();
        }
      }
      drawOverlays(ctx, marks, showPitch ? analysis : null, t0, t1, tToX, yOfMidi, specTop, specH, selectedId);
      ctx.restore();
    }

    // waveform
    ctx.fillStyle = "#0d0f14";
    ctx.fillRect(GUTTER, waveTop, plotW, waveH);
    const peaks = player.peaks;
    if (peaks) {
      const mid = waveTop + waveH / 2;
      const amp = Math.max(1, waveH / 2 - 2);
      ctx.fillStyle = "#66cdb5";
      const nF = peaks.length / 2;
      for (let x = 0; x < plotW; x++) {
        const ta = t0 + x / pps;
        const tb = t0 + (x + 1) / pps;
        let fa = Math.floor(ta * FR);
        let fb = Math.max(fa + 1, Math.ceil(tb * FR));
        if (fa >= nF) break;
        fb = Math.min(fb, nF);
        let mn = 0;
        let mx = 0;
        for (let f = Math.max(0, fa); f < fb; f++) {
          mn = Math.min(mn, peaks[2 * f]);
          mx = Math.max(mx, peaks[2 * f + 1]);
        }
        ctx.fillRect(GUTTER + x, mid - mx * amp, 1, Math.max(1, (mx - mn) * amp));
      }
    }

    // lyrics lane
    if (lyrH > 0) {
      ctx.fillStyle = "#151821";
      ctx.fillRect(GUTTER, lyrTop, plotW, lyrH);
      if (editable && !morae.length) {
        ctx.font = "12px system-ui, sans-serif";
        ctx.fillStyle = "#a9bcb4";
        ctx.textAlign = "left";
        ctx.fillText("Drag here to add lyrics", GUTTER + 10, lyrTop + lyrH / 2 + 4);
      }
      ctx.font = "15px 'Noto Sans JP', 'Yu Gothic UI', 'Meiryo', sans-serif";
      ctx.textBaseline = "middle";
      ctx.textAlign = "center";
      const playT = player.time();
      const preview = drag.current?.kind === "mora" ? drag.current.tokens : null;
      morae.forEach((m) => {
        const edited = preview?.[m.ti].morae[m.mi];
        const start = edited?.start ?? m.start;
        const end = edited?.end ?? m.end;
        const x0 = tToX(start);
        const x1 = tToX(end);
        if (x1 < GUTTER || x0 > width) return;
        const active = playT >= start && playT < end;
        ctx.fillStyle = active
          ? "rgba(255, 214, 102, 0.35)"
          : m.ti % 2
            ? "rgba(255,255,255,0.08)"
            : "rgba(255,255,255,0.14)";
        ctx.fillRect(x0, lyrTop + 18, Math.max(1, x1 - x0 - 1), lyrH - 20);
        if (m.mi === 0) {
          ctx.fillStyle = active ? "#f5ce7c" : "#79a699";
          ctx.fillRect(x0, lyrTop + 3, 1, lyrH - 5);
        }
        // Ad-libs the aligner heard but the text leaves out read as (あ).
        const inserted = !!lyrics?.[m.ti]?.inserted;
        ctx.fillStyle = active ? "#ffd666" : inserted ? "#9aa6af" : "#e8ecf4";
        drawLyric(ctx, inserted ? `(${m.kana})` : m.kana, Math.max(GUTTER, x0), Math.min(width, x1), lyrTop + 18 + (lyrH - 20) / 2);
      });
      // token surfaces (kanji) above their morae
      ctx.font = "600 12px 'Noto Sans JP', 'Yu Gothic UI', sans-serif";
      (preview ?? lyrics)?.forEach((tok) => {
        if (!tok.morae.length || (!editable && ((tok.morae.length === 1 && tok.surface === tok.reading) ||
            (script === "pinyin" && tok.language === "zh")))) return;
        const start = tok.morae[0]?.start ?? tok.start,
          end = tok.morae.at(-1)?.end ?? tok.end;
        if (start == null || end == null) return;
        const x0 = tToX(start),
          x1 = tToX(end);
        if (x1 < GUTTER || x0 > width) return;
        ctx.strokeStyle = "rgba(255,255,255,0.35)";
        ctx.beginPath();
        ctx.moveTo(x0 + 1, lyrTop + 13);
        ctx.lineTo(x1 - 1, lyrTop + 13);
        ctx.stroke();
        ctx.fillStyle = "#d6e9e5";
        drawLyric(ctx, tok.surface, Math.max(GUTTER, x0), Math.min(width, x1), lyrTop + 7);
      });
    }

    // label lanes
    lanes.forEach((lab, i) => {
      const y = laneTop + i * LANE_H;
      ctx.fillStyle = i % 2 ? "#161922" : "#1a1d27";
      ctx.fillRect(GUTTER, y, plotW, LANE_H);
      const pi = probs ? probs.labels.indexOf(lab.id) : -1;
      if (probs && pi >= 0) {
        const p = probs.data[pi];
        ctx.fillStyle = lab.color;
        for (let x = 0; x < plotW; x += 2) {
          const fa = Math.floor((t0 + x / pps) * FR);
          const fb = Math.max(fa + 1, Math.floor((t0 + (x + 2) / pps) * FR));
          let mx = 0;
          for (let f = Math.max(0, fa); f < Math.min(p.length, fb); f++) mx = Math.max(mx, p[f]);
          if (mx > 0.04) {
            ctx.globalAlpha = Math.min(0.55, mx * 0.6);
            ctx.fillRect(GUTTER + x, y + LANE_H - 5, 2, 4);
          }
        }
        ctx.globalAlpha = 1;
      }
      const drawRegion = (r: { s: number; e: number; id?: string }, kind: "ann" | "sugg" | "temp") => {
        const x0 = tToX(r.s);
        const x1 = tToX(r.e);
        if (x1 < GUTTER || x0 > width) return;
        const w = Math.max(2, x1 - x0);
        ctx.fillStyle = lab.color;
        ctx.globalAlpha = kind === "sugg" ? 0.33 : kind === "temp" ? 0.6 : 0.88;
        ctx.beginPath();
        const pos = lab.anchor;
        const left = x0,
          right = x0 + w,
          top = y + 3,
          bottom = y + LANE_H - 3,
          mid = (top + bottom) / 2;
        const cap = Math.min(7, w / 2);
        if (pos === "start" || pos === "end") {
          ctx.moveTo(left, pos === "end" ? mid : top);
          ctx.lineTo(pos === "start" ? right - cap : right, top);
          ctx.lineTo(right, pos === "start" ? mid : bottom);
          ctx.lineTo(pos === "end" ? left + cap : left, bottom);
          ctx.closePath();
        } else ctx.roundRect(left, top, w, bottom - top, 3);
        ctx.fill();
        ctx.globalAlpha = 1;
        if (kind === "sugg") {
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = lab.color;
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.setLineDash([]);
        }
        if (r.id && r.id === selectedId) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.stroke();
        }
        if (w > 16) {
          ctx.fillStyle = kind === "sugg" ? "#e8ecf4" : "#0b0d12";
          ctx.font = "bold 12px 'Segoe UI Symbol', 'Noto Sans JP', sans-serif";
          ctx.textAlign = "left";
          ctx.fillText(lab.symbol, x0 + 4, y + LANE_H / 2 + 1);
        }
      };
      for (const s of suggestions)
        if (s.label === lab.id) drawRegion({ s: s.start, e: s.end, id: s.id }, "sugg");
      for (const r of regions)
        if (r.label === lab.id) drawRegion({ s: r.start, e: r.end, id: r.id }, "ann");
      const tr = tempRegion.current;
      if (tr && tr.label === lab.id) drawRegion({ s: Math.min(tr.s, tr.e), e: Math.max(tr.s, tr.e) }, "temp");
    });

    // review range shading
    if (reviewRange) {
      ctx.fillStyle = "rgba(0,0,0,0.45)";
      const xa = tToX(reviewRange[0]);
      const xb = tToX(reviewRange[1]);
      if (xa > GUTTER) ctx.fillRect(GUTTER, RULER_H, xa - GUTTER, H - RULER_H);
      if (xb < width) ctx.fillRect(xb, RULER_H, width - xb, H - RULER_H);
    }

    if (tempRegion.current) {
      const tr = tempRegion.current;
      ctx.fillStyle = visible.find((l) => l.id === tr.label)?.color ?? "#8ce6c7";
      ctx.globalAlpha = 0.22;
      ctx.fillRect(tToX(Math.min(tr.s, tr.e)), RULER_H, Math.abs(tr.e - tr.s) * pps, laneTop - RULER_H);
      ctx.globalAlpha = 1;
    }
    // selection
    const ranges = props.pickedRanges?.length ? props.pickedRanges : selection ? [selection] : [];
    for (const [start, end] of ranges) {
      const xa = tToX(start);
      const xb = tToX(end);
      ctx.fillStyle = "rgba(120, 170, 255, 0.16)";
      ctx.fillRect(xa, 0, xb - xa, H);
      ctx.strokeStyle = "rgba(140, 185, 255, 0.8)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(xa + 0.5, 0);
      ctx.lineTo(xa + 0.5, H);
      ctx.moveTo(xb - 0.5, 0);
      ctx.lineTo(xb - 0.5, H);
      ctx.stroke();
    }

    // ruler
    ctx.fillStyle = "#1a2027";
    ctx.fillRect(GUTTER, 0, plotW, RULER_H);
    const step = niceStep(1 / pps);
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.fillStyle = "#c3cedb";
    ctx.font = "12px Consolas, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (let t = Math.floor(t0 / step) * step; t <= t1; t += step) {
      const x = Math.round(tToX(t)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, RULER_H - 7);
      ctx.lineTo(x, RULER_H);
      ctx.stroke();
      ctx.fillText(fmtTime(t, step), x + 3, RULER_H / 2 - 1);
      ctx.fillStyle = "rgba(210,228,243,0.12)";
      ctx.fillRect(x, waveTop, 1, waveH + specH);
      ctx.fillStyle = "#c3cedb";
    }

    if (player.loop) {
      ctx.fillStyle = "#f3c478";
      ctx.fillRect(tToX(player.loop[0]), 0, tToX(player.loop[1]) - tToX(player.loop[0]), 3);
    }
    if (inPoint !== null) {
      const x = Math.round(tToX(inPoint));
      ctx.fillStyle = "#99e7cb";
      ctx.fillRect(x, RULER_H, 2, H - RULER_H);
      ctx.fillRect(x, 3, 23, RULER_H - 6);
      ctx.fillStyle = "#102b22";
      ctx.font = "bold 11px system-ui, sans-serif";
      ctx.fillText("IN", x + 5, RULER_H / 2);
    }
    // playhead
    const ph = player.time();
    const xp = tToX(ph);
    ctx.strokeStyle = "#ffe3aa";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(xp, 0);
    ctx.lineTo(xp, H);
    ctx.stroke();
    ctx.fillStyle = "#ffe3aa";
    ctx.beginPath();
    ctx.moveTo(xp - 5, 0);
    ctx.lineTo(xp + 5, 0);
    ctx.lineTo(xp + 5, 6);
    ctx.lineTo(xp, 11);
    ctx.lineTo(xp - 5, 6);
    ctx.fill();
    // Use the committed/clamped lyric edge's time in the same coordinate
    // system as the acoustic tracks, even if the pointer has moved past it.
    if (boundary.current && (tool === "select" || tool === "knife") && editable) {
      const { time, side, other } = boundary.current;
      const knife = side === "cut" || side === "rest";
      const x = tToX(time);
      if (x >= GUTTER && x <= width) {
        if (other !== undefined) {
          const x0 = tToX(other);
          ctx.fillStyle = "rgba(255, 190, 114, 0.28)";
          ctx.fillRect(Math.min(x0, x), lyrTop + 18, Math.abs(x - x0), lyrH - 20);
          ctx.fillStyle = "#ffc27d";
          ctx.fillRect(x0, lyrTop, 1, lyrH);
        }
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, laneTop);
        ctx.strokeStyle = "#0a151c";
        ctx.lineWidth = 3;
        ctx.stroke();
        ctx.strokeStyle = knife ? "#ffc27d" : "#9bffe1";
        ctx.lineWidth = 1;
        ctx.stroke();
        const text = side === "rest" && other !== undefined
          ? `Rest ${Math.round(Math.abs(time - other) * 1000)} ms`
          : `${side === "cut" ? "Cut" : side === "start" ? "Start" : "End"} ${time.toFixed(3)} s`;
        ctx.font = "bold 11px ui-monospace, monospace";
        const w = ctx.measureText(text).width + 12;
        const left = Math.max(GUTTER, x + w + 4 <= width ? x + 3 : x - w - 3);
        ctx.fillStyle = knife ? "#ffc27d" : "#a1f0d7";
        ctx.fillRect(left, 3, w, RULER_H - 6);
        ctx.fillStyle = "#112720";
        ctx.textAlign = "left";
        ctx.fillText(text, left + 6, RULER_H / 2);
      }
    }
    ctx.restore();

    // gutter
    ctx.fillStyle = "#1a2027";
    ctx.fillRect(0, 0, GUTTER, H);
    ctx.strokeStyle = "#2b3042";
    ctx.beginPath();
    ctx.moveTo(GUTTER - 0.5, 0);
    ctx.lineTo(GUTTER - 0.5, H);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.font = "11px system-ui, sans-serif";
    if (specH > 0) {
      let lastLabelY = Infinity;
      for (let m = Math.ceil(lo); m <= hi; m++) {
        if (m % 12 === 0 || (hi - lo < 30 && m % 12 === 7) || hi - lo < 16) {
          const y = yOfMidi(m);
          if (lastLabelY - y < 13 || y > lyrTop - 5 || y < specTop + 5) continue;
          ctx.fillStyle = m % 12 === 0 ? "#d9e3f1" : "#aab8c7";
          ctx.fillText(midiName(m), GUTTER - 6, y);
          lastLabelY = y;
        }
      }
      ctx.fillStyle = "#a0b2bf";
      ctx.textAlign = "left";
      ctx.fillText("Pitch", 10, specTop + 14);
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "#a0b2bf";
    ctx.fillText("Waveform", 10, waveTop + waveH / 2);
    if (lyrH > 0) ctx.fillText("Lyrics", 10, lyrTop + lyrH / 2);
    ctx.font = "12px system-ui, sans-serif";
    lanes.forEach((lab, i) => {
      const y = laneTop + i * LANE_H + LANE_H / 2;
      ctx.fillStyle = lab.color;
      ctx.fillRect(0, y - LANE_H / 2 + 1, 3, LANE_H - 2);
      ctx.fillStyle = "#d5dbe7";
      const name = lab.name.split(" (")[0];
      const room = GUTTER - 16;
      let caption = name;
      if (ctx.measureText(name).width > room) {
        while (caption && ctx.measureText(caption + "…").width > room) caption = caption.slice(0, -1);
        caption += "…";
      }
      ctx.fillText(caption, 10, y + 1);
    });
    ctx.fillStyle = "#9aa4b8";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(fmtTime(ph, 0.01), 6, RULER_H / 2);
  }, [
    width,
    tool,
    positionInlineEditor,
    layout,
    plotW,
    tiles,
    marks,
    script,
    GUTTER,
    spectrogram,
    analysis,
    showNotes,
    showPitch,
    showSpec,
    player,
    morae,
    lyrics,
    lanes,
    probs,
    suggestions,
    regions,
    selectedId,
    reviewRange,
    selection,
    props.pickedRanges,
    props.inlineEdit,
    inPoint,
    editable,
  ]);

  // animation loop
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      const ph = player.time();
      const jumped = lastPlayhead.current >= 0 && Math.abs(lastPlayhead.current - ph) > 0.09;
      if (((follow && player.playing) || (!player.playing && jumped)) && drag.current === null) {
        const v = view.current;
        const span = plotW / v.pps;
        if (ph > v.t0 + span * (player.playing ? 0.92 : 1) || ph < v.t0) {
          v.t0 = ph - span * 0.08;
          clampView();
          dirty.current = true;
        }
      }
      if (dirty.current || ph !== lastPlayhead.current) {
        dirty.current = false;
        lastPlayhead.current = ph;
        draw();
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [draw, player, plotW, clampView, follow]);

  // wheel: scroll / zoom / pitch
  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      const rect = el.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const v = view.current;
      const unit = ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? plotW : 1;
      const zoom = ev.ctrlKey || ev.metaKey;
      if (drag.current || pinch.current) return;
      const delta = (ev.deltaY || ev.deltaX) * unit;
      const pitchView = pitch.current;
      const pitchSpan = pitchView.hi - pitchView.lo;
      const low = Math.min(0, fittedPitch.current.lo), high = Math.max(127, fittedPitch.current.hi);
      if (zoom && ev.shiftKey && layout.specH > 0) {
        const fraction = y >= layout.specTop && y <= layout.lyrTop
          ? (y - layout.specTop) / layout.specH : 0.5;
        const anchor = pitchView.hi - pitchSpan * fraction;
        const span = Math.min(high - low, Math.max(4, pitchSpan * Math.exp(delta * 0.003)));
        const hi = Math.min(high, Math.max(low + span, anchor + span * fraction));
        pitch.current = { hi, lo: hi - span };
      } else if (zoom && !ev.shiftKey) {
        const px = Math.max(GUTTER, Math.min(width, x)) - GUTTER;
        const anchor = v.t0 + px / v.pps;
        v.pps *= Math.exp(Math.max(-1, Math.min(1, -delta * 0.004)));
        clampView();
        v.t0 = anchor - px / v.pps;
        clampView();
      } else if (!zoom && (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY))) {
        const dx = Math.abs(ev.deltaX) > Math.abs(ev.deltaY) ? ev.deltaX : ev.deltaY;
        v.t0 += dx * unit / v.pps;
        clampView();
      } else if (!zoom && pages > 1 && (y >= layout.laneTop || !layout.specH)) {
        laneScroll.current += delta;
        if (Math.abs(laneScroll.current) >= 48) {
          const direction = Math.sign(laneScroll.current);
          laneScroll.current = 0;
          setLanePage(p => Math.max(0, Math.min(pages - 1, Math.min(p, pages - 1) + direction)));
        }
      } else if (!zoom && layout.specH > 0) {
        const lo = Math.min(high - pitchSpan, Math.max(low, pitchView.lo - delta * pitchSpan / Math.max(160, layout.specH)));
        pitch.current = { lo, hi: lo + pitchSpan };
      }
      boundary.current = null;
      dirty.current = true;
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    // Safari sends native trackpad gesture events instead of Ctrl+wheel.
    let gesture: { scale: number; time: number; x: number } | null = null;
    type Pinch = Event & { scale: number; clientX: number };
    const gestureStart = (event: Event) => {
      event.preventDefault();
      const x = Math.min(width, Math.max(GUTTER, (event as Pinch).clientX - el.getBoundingClientRect().left));
      gesture = { scale: view.current.pps, time: xToT(x), x };
    };
    const gestureChange = (event: Event) => {
      event.preventDefault();
      if (!gesture) return;
      view.current.pps = gesture.scale * (event as Pinch).scale;
      clampView();
      view.current.t0 = gesture.time - (gesture.x - GUTTER) / view.current.pps;
      clampView();
      dirty.current = true;
    };
    el.addEventListener("gesturestart", gestureStart, { passive: false });
    el.addEventListener("gesturechange", gestureChange, { passive: false });
    return () => {
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("gesturestart", gestureStart);
      el.removeEventListener("gesturechange", gestureChange);
    };
  });

  // ---------------------------------------------------------------- hit testing
  type Hit =
    | { zone: "lane"; label: string; region?: Region; isSugg?: boolean; edge?: "l" | "r" }
    | { zone: "lyrics"; mora?: number; edge?: "start" | "end" }
    | { zone: "scrub" }
    | { zone: "gutter" };

  const hitTest = (x: number, y: number): Hit => {
    if (x < GUTTER) return { zone: "gutter" };
    const { lyrTop, lyrH, laneTop } = layout;
    if (y >= laneTop) {
      const i = Math.floor((y - laneTop) / LANE_H);
      const lab = lanes[i];
      if (!lab) return { zone: "scrub" };
      const t = xToT(x);
      const find = (list: Region[], isSugg: boolean): Hit | null => {
        for (let k = list.length - 1; k >= 0; k--) {
          const r = list[k];
          if (r.label !== lab.id) continue;
          const xa = tToX(r.start);
          const xb = tToX(r.end);
          if (x >= xa - EDGE_PX && x <= xb + EDGE_PX) {
            if (editable && Math.abs(x - xa) <= EDGE_PX && xb - xa > 2 * EDGE_PX)
              return { zone: "lane", label: lab.id, region: r, isSugg, edge: "l" };
            if (editable && Math.abs(x - xb) <= EDGE_PX)
              return { zone: "lane", label: lab.id, region: r, isSugg, edge: "r" };
            if (t >= r.start && t <= r.end) return { zone: "lane", label: lab.id, region: r, isSugg };
          }
        }
        return null;
      };
      return find(regions, false) ?? find(suggestions, true) ?? { zone: "lane", label: lab.id };
    }
    if (lyrH > 0 && y >= lyrTop && y < lyrTop + lyrH) {
      let best: { mora: number; edge: "start" | "end"; d: number } | null = null;
      morae.forEach((m, k) => {
        for (const edge of ["start", "end"] as const) {
          const d = Math.abs(tToX(edge === "start" ? m.start : m.end) - x);
          const tolerance = Math.min(EDGE_PX, (m.end - m.start) * view.current.pps / 4);
          const inside = x >= tToX(m.start) - 1 && x <= tToX(m.end) + 1;
          if (inside && y >= lyrTop + 18 && d <= tolerance && (!best || d < best.d)) best = { mora: k, edge, d };
        }
      });
      if (best && editable && tool !== "knife") return { zone: "lyrics", mora: (best as any).mora, edge: (best as any).edge };
      const t = xToT(x);
      const k = morae.findIndex((m) => t >= m.start && t < m.end);
      return { zone: "lyrics", mora: k >= 0 ? k : undefined };
    }
    const picking = tool === "select" || tool === "erase";
    if (picking && layout.specH && y >= lyrTop - 9 && y < lyrTop) {
      const t = xToT(x);
      const hit = marks.find(
        (m) => m.label.category === "timbre" && t >= m.region.start && t <= m.region.end,
      );
      if (hit) return { zone: "lane", label: hit.label.id, region: hit.region, isSugg: hit.suggestion };
    }
    if (y >= layout.specTop && y < layout.specTop + layout.specH && showPitch && analysis && picking) {
      const t = xToT(x),
        m = analysis.midi[Math.round(t * FR)],
        p = pitch.current;
      if (m != null && Math.abs(y - (layout.specTop + ((p.hi - m) / (p.hi - p.lo)) * layout.specH)) < 10) {
        const hit = marks.find(
          (mark) => mark.label.category === "pitch" && t >= mark.region.start && t <= mark.region.end,
        );
        if (hit) return { zone: "lane", label: hit.label.id, region: hit.region, isSugg: hit.suggestion };
      }
    }
    return { zone: "scrub" };
  };

  const pos = (ev: React.PointerEvent) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
  };

  const lyricAt = (x: number, y: number): LyricInterval | null => {
    const t = xToT(x);
    if (y < layout.lyrTop + 18) {
      const ti = lyrics?.findIndex(word => {
        const { start, end } = wordSpan(word);
        return start != null && end != null && start <= t && t < end;
      }) ?? -1;
      if (ti >= 0) {
        const { start, end } = wordSpan(lyrics![ti]);
        return { ti, mi: null, start: start!, end: end! };
      }
    }
    return morae.find(m => m.start <= t && t < m.end) ?? null;
  };
  function gapAt(t: number): Range {
    const left = morae.reduce((edge, m) => m.end <= t ? Math.max(edge, m.end) : edge, 0);
    const right = morae.reduce((edge, m) => m.start >= t ? Math.min(edge, m.start) : edge, duration);
    return [left, right];
  }
  function pickLyric(x: number, y: number, ev: React.PointerEvent) {
    const picked = lyricAt(x, y);
    if (!picked) return;
    props.onPickLyric?.(picked, ev.shiftKey, ev.ctrlKey || ev.metaKey);
    if (!ev.shiftKey && !ev.ctrlKey && !ev.metaKey) player.seek(picked.start);
  }

  // Snap the last pixel to the existing edge to avoid slivers on a second click or a rest drag.
  function knifeTime(unit: LyricInterval, t: number) {
    return lyricCutTime(unit, t, 1 / view.current.pps);
  }
  function knifeGesture(d: Extract<Drag, { kind: "knife" }>, x: number, y: number) {
    if (y < layout.lyrTop || y >= layout.laneTop || x < GUTTER || x > width) return null;
    const end = Math.abs(x - d.x0) < 3 ? d.start : knifeTime(d.unit, xToT(x));
    if (end === d.start) return d.start > d.unit.start && d.start < d.unit.end
      ? { side: "cut" as const, time: d.start } : null;
    if (Math.min(end, d.start) <= d.unit.start && Math.max(end, d.start) >= d.unit.end) return null;
    return { side: "rest" as const, time: end, other: d.start };
  }

  const onPointerDown = (ev: React.PointerEvent) => {
    if (ev.button > 1) return;
    if (props.inlineEdit) { canvasRef.current?.focus(); return; }
    const { x, y } = pos(ev);
    boundary.current = null;
    dirty.current = true;
    canvasRef.current?.setPointerCapture(ev.pointerId);
    if (ev.pointerType === "touch") {
      touches.current.set(ev.pointerId, { x, y });
      if (touches.current.size >= 2) {
        const [a, b] = touches.current.values();
        drag.current = null;
        tempRegion.current = null;
        props.onCancelEdit?.();
        pinch.current = {
          distance: Math.max(5, Math.hypot(a.x - b.x, a.y - b.y)),
          pps: view.current.pps,
          anchor: xToT((a.x + b.x) / 2),
        };
        dirty.current = true;
        return;
      }
    }
    if (ev.button === 1 || tool === "pan" || (ev.button === 0 && ev.altKey && x >= GUTTER)) {
      ev.preventDefault();
      drag.current = { kind: "pan", x0: x, t0: view.current.t0 };
      return;
    }
    if (ev.button !== 0) return;
    const h = hitTest(x, y);
    const t = Math.max(0, Math.min(duration, xToT(x)));
    if (tool === "erase" && editable) {
      const picked = h.zone === "lyrics" ? lyricAt(x, y) : null;
      if (h.zone === "lane" && h.region && props.onEraseRegion) {
        onSelection(null);
        onSelect(null);
        props.onEraseRegion(h.region.id);
      } else if (picked && props.onEraseLyric) {
        props.onEraseLyric(picked);
      } else {
        drag.current = { kind: "scrub", x0: x, t0: t, moved: false };
      }
      dirty.current = true;
      return;
    }
    if (tool === "draw" && editable && activeLabel && x >= GUTTER && y >= RULER_H && y < layout.lyrTop) {
      onSelection(null);
      onSelect(null);
      drag.current = { kind: "create", label: activeLabel, t0: t, t1: t };
      tempRegion.current = { label: activeLabel, s: t, e: t };
    } else if (h.zone === "lane" && tool !== "knife") {
      onSelection(null);
      if (h.region) {
        onSelect(h.region.id);
        if (editable && h.edge) {
          drag.current = { kind: "resize", id: h.region.id, side: h.edge, s: h.region.start, e: h.region.end };
        } else if (editable) {
          drag.current = {
            kind: "move",
            id: h.region.id,
            x0: x,
            grab: t - h.region.start,
            len: h.region.end - h.region.start,
            s: h.region.start,
            e: h.region.end,
            moved: false,
          };
        } else {
          player.seek(h.region.start);
        }
      } else if (editable && onCreate) {
        onSelect(null);
        drag.current = { kind: "create", label: h.label, t0: t, t1: t };
        tempRegion.current = { label: h.label, s: t, e: t };
      } else {
        drag.current = { kind: "scrub", x0: x, t0: t, moved: false };
      }
    } else if (h.zone === "lyrics") {
      if (tool === "knife" && h.mora !== undefined) {
        if (!lyrics || !props.onCutLyric) return;
        const unit = morae[h.mora];
        drag.current = { kind: "knife", unit, source: lyrics, x0: x, start: knifeTime(unit, t) };
        boundary.current = knifeGesture(drag.current, x, y);
      } else if (editable && tool === "draw" && activeLabel && h.mora !== undefined && lyrics) {
        const m = morae[h.mora],
          anchor = visible.find((l) => l.id === activeLabel)?.anchor;
        let s = m.start,
          e = m.end;
        if (anchor === "start") e = s + (e - s) * 0.2;
        if (anchor === "end") s = e - (e - s) * 0.15;
        if (anchor === "between") {
          const atStart = t < (s + e) / 2;
          const neighbor = morae[h.mora + (atStart ? -1 : 1)];
          const edge = atStart ? s : e;
          const portion = (e - s) * 0.15;
          s = atStart ? edge : edge - portion;
          e = atStart ? edge + portion : edge;
          if (neighbor && atStart && edge - neighbor.end <= 0.35)
            s = neighbor.end - (neighbor.end - neighbor.start) * 0.15;
          if (neighbor && !atStart && neighbor.start - edge <= 0.35)
            e = neighbor.start + (neighbor.end - neighbor.start) * 0.15;
        }
        if (e > s) drag.current = { kind: "stamp", label: activeLabel, s, e };
      } else if (editable && h.mora !== undefined && h.edge && lyrics && !ev.shiftKey && !ev.ctrlKey && !ev.metaKey) {
        const m = morae[h.mora];
        const prev = h.edge === "start" ? morae[h.mora - 1] : morae[h.mora + 1];
        const linked =
          !!prev &&
          Math.abs((h.edge === "start" ? prev.end : prev.start) - m[h.edge]) < 0.0005;
        drag.current = { kind: "mora", idx: h.mora, side: h.edge, linked, tokens: structuredClone(lyrics), source: lyrics, x0: x, moved: false };
        boundary.current = { time: m[h.edge], side: h.edge };
      } else if (editable && tool !== "knife" && h.mora !== undefined && lyricAt(x, y)) {
        pickLyric(x, y, ev);
      } else if (h.mora !== undefined) {
        player.seek(morae[h.mora].start);
      } else {
        drag.current = { kind: "scrub", x0: x, t0: t, moved: false, gap: editable ? gapAt(t) : undefined,
          wordInGap: editable && tool === "select" && lyricAt(x, y)?.mi === null };
      }
    } else if (h.zone === "scrub" || (tool === "knife" && h.zone === "lane")) {
      drag.current = { kind: "scrub", x0: x, t0: t, moved: false };
    }
    dirty.current = true;
  };

  const onPointerMove = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    const { x, y } = pos(ev);
    if (ev.pointerType === "touch" && touches.current.has(ev.pointerId)) {
      touches.current.set(ev.pointerId, { x, y });
      if (pinch.current) {
        if (touches.current.size >= 2) {
          const [a, b] = touches.current.values(),
            g = pinch.current;
          view.current.pps = (g.pps * Math.max(5, Math.hypot(a.x - b.x, a.y - b.y))) / g.distance;
          clampView();
          view.current.t0 = g.anchor - ((a.x + b.x) / 2 - GUTTER) / view.current.pps;
          clampView();
          dirty.current = true;
        }
        return;
      }
    }
    const d = drag.current;
    const t = Math.max(0, Math.min(duration, xToT(x)));
    if (!d) {
      const h = hitTest(x, y);
      const unit = h.zone === "lyrics" && h.mora !== undefined ? morae[h.mora] : undefined;
      const cutTime = unit && tool === "knife" && props.onCutLyric ? knifeTime(unit, t) : null;
      const edge = unit && cutTime != null && unit.start < cutTime && cutTime < unit.end
        ? { time: cutTime, side: "cut" as const }
        : tool === "select" && h.zone === "lyrics" && unit && h.edge ? { time: unit[h.edge], side: h.edge } : null;
      if (edge?.time !== boundary.current?.time || edge?.side !== boundary.current?.side) {
        boundary.current = edge;
        dirty.current = true;
      }
      const mark = h.zone === "lane" && h.region ? marks.find((m) => m.region.id === h.region!.id) : undefined;
      const gutterLane = x < GUTTER && y >= layout.laneTop ? lanes[Math.floor((y - layout.laneTop) / LANE_H)] : null;
      const erasing = tool === "erase" && editable
        ? h.zone === "lane" && h.region ? `Click to delete this ${mark?.label.name.split(" (")[0] ?? "annotation"}`
          : h.zone === "lyrics" && lyricAt(x, y) ? "Click to delete this lyric and leave silence" : ""
        : null;
      ev.currentTarget.title = erasing != null ? erasing : tool === "knife" && h.zone === "lyrics" ? "" : mark
        ? `${mark.label.name} · ${timecode(mark.region.start)}–${timecode(mark.region.end)}`
        : unit ? [lyrics?.[unit.ti].surface, unit.kana, `${unit.start.toFixed(3)}–${unit.end.toFixed(3)} s`,
            tool === "draw" ? "Click to stamp technique" : (props.onInlineEdit || props.onEditReading) && tool === "select"
            ? (editable ? "Click to select · Shift to extend · Ctrl/⌘ to toggle · Double-click to edit" : "Double-click to edit reading") : "Click to seek",
            edge && "Drag to retime edge"].filter(Boolean).join(" · ")
          : gutterLane ? gutterLane.name
          : editable && h.zone === "lyrics" ? "Drag to enter lyrics · Double-click between syllables to fill the gap"
          : x < GUTTER && y >= layout.specTop && y < layout.lyrTop ? "Double-click to fit sung pitch range" : "";
      let c = "default";
      if (tool === "pan") c = "grab";
      else if (erasing != null) c = erasing ? "var(--eraser-cursor)" : h.zone === "scrub" ? "text" : "default";
      else if (tool === "knife" && h.zone === "lyrics") c = unit ? "var(--knife-cursor)" : "text";
      else if (tool === "knife" && h.zone === "lane") c = "text";
      else if (tool === "draw" && x >= GUTTER && y < layout.lyrTop) c = "crosshair";
      else if (h.zone === "lane")
        c = h.edge ? "ew-resize" : h.region ? (editable ? "grab" : "pointer") : editable ? "crosshair" : "default";
      else if (h.zone === "lyrics") c = h.edge ? "ew-resize" : "pointer";
      else if (h.zone === "scrub") c = "text";
      if (c !== cursor) setCursor(c);
      return;
    }
    if (d.kind === "knife") {
      boundary.current = knifeGesture(d, x, y);
    } else if (d.kind === "pan") {
      view.current.t0 = d.t0 - (x - d.x0) / view.current.pps;
      clampView();
    } else if (d.kind === "scrub") {
      if (Math.abs(x - d.x0) > 3) d.moved = true;
      const end = d.gap ? Math.max(d.gap[0], Math.min(d.gap[1], t)) : t;
      if (d.moved) onSelection([Math.min(d.t0, end), Math.max(d.t0, end)]);
    } else if (d.kind === "create") {
      d.t1 = t;
      tempRegion.current = { label: d.label, s: d.t0, e: t };
    } else if (d.kind === "move") {
      if (!d.moved && Math.abs(x - d.x0) < 3) return;
      const s = Math.max(0, Math.min(duration - d.len, t - d.grab));
      d.s = s;
      d.e = s + d.len;
      d.moved = true;
      onChange?.(d.id, d.s, d.e, false);
    } else if (d.kind === "resize") {
      if (d.side === "l") d.s = Math.max(0, Math.min(t, d.e - 0.001));
      else d.e = Math.min(duration, Math.max(t, d.s + 0.001));
      onChange?.(d.id, d.s, d.e, false);
    } else if (d.kind === "mora") {
      if (!d.moved && Math.abs(x - d.x0) < 3) return;
      d.moved = true;
      if (lyrics !== d.source) {
        drag.current = null;
        boundary.current = null;
        dirty.current = true;
        return;
      }
      const m = morae[d.idx];
      const tok = d.tokens[m.ti].morae[m.mi];
      const ms = Math.round(t * 1000) / 1000;
      if (d.side === "start") {
        const prev = morae[d.idx - 1];
        const limit = d.linked ? prev.start + 0.001 : (prev?.end ?? 0);
        if (limit > m.end - 0.001) return;
        tok.start = Math.round(Math.max(limit, Math.min(ms, m.end - 0.001)) * 1000) / 1000;
        if (d.linked) d.tokens[prev.ti].morae[prev.mi].end = tok.start;
      } else {
        const next = morae[d.idx + 1];
        const limit = d.linked ? next.end - 0.001 : (next?.start ?? duration);
        if (limit < m.start + 0.001) return;
        tok.end = Math.round(Math.min(limit, Math.max(ms, m.start + 0.001)) * 1000) / 1000;
        if (d.linked) d.tokens[next.ti].morae[next.mi].start = tok.end;
      }
      boundary.current = { time: tok[d.side]!, side: d.side };
    }
    dirty.current = true;
  };

  const onPointerUp = (ev: React.PointerEvent) => {
    touches.current.delete(ev.pointerId);
    if (pinch.current) {
      if (!touches.current.size) pinch.current = null;
      return;
    }
    const d = drag.current;
    drag.current = null;
    boundary.current = null;
    canvasRef.current?.releasePointerCapture(ev.pointerId);
    if (!d) return;
    if (d.kind === "knife") {
      if (tool === "knife" && lyrics === d.source) {
        const { x, y } = pos(ev);
        const gesture = knifeGesture(d, x, y);
        if (gesture) props.onCutLyric?.(d.unit, d.start, gesture.time);
      }
    } else if (d.kind === "stamp") {
      onCreate?.(d.label, d.s, d.e);
    } else if (d.kind === "scrub" && !d.moved) {
      if (d.wordInGap) pickLyric(pos(ev).x, pos(ev).y, ev);
      else {
        onSelection(null);
        onSelect(null);
        player.seek(d.t0);
      }
    } else if (d.kind === "scrub" && d.gap) {
      const t = Math.max(d.gap[0], Math.min(d.gap[1], xToT(pos(ev).x)));
      const start = Math.max(d.gap[0], Math.round(Math.min(d.t0, t) * 1000) / 1000);
      const end = Math.min(d.gap[1], Math.round(Math.max(d.t0, t) * 1000) / 1000);
      if (end > start) props.onInlineEdit?.({ kind: "insert", start, end });
    } else if (d.kind === "create") {
      tempRegion.current = null;
      const s = Math.min(d.t0, d.t1);
      const e = Math.max(d.t0, d.t1);
      if ((e - s) * view.current.pps >= 3) onCreate?.(d.label, s, e);
      else player.seek(d.t0);
    } else if (d.kind === "move") {
      if (d.moved) onChange?.(d.id, d.s, d.e, true);
    } else if (d.kind === "resize") {
      onChange?.(d.id, d.s, d.e, true);
    } else if (d.kind === "mora" && lyrics === d.source) {
      const m = morae[d.idx];
      if (!d.moved) pickLyric(pos(ev).x, pos(ev).y, ev);
      else if (d.tokens[m.ti].morae[m.mi][d.side] !== m[d.side]) onLyricsChange?.(d.tokens);
    }
    dirty.current = true;
  };

  return (
    <div ref={wrapRef} className="timeline">
      <canvas
        ref={canvasRef}
        style={{ cursor, display: "block", touchAction: "none" }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerLeave={() => {
          if (drag.current?.kind !== "mora" && drag.current?.kind !== "knife") { boundary.current = null; dirty.current = true; }
        }}
        aria-label="Audio timeline"
        tabIndex={0}
        onKeyDown={e => {
          if (e.key === "Escape" && (drag.current?.kind === "knife" || (drag.current?.kind === "scrub" && drag.current.gap))) {
            drag.current = null;
            boundary.current = null;
            dirty.current = true;
            onSelection(null);
            e.stopPropagation();
          }
        }}
        onDoubleClick={(e) => {
          if (props.inlineEdit) return;
          const box = e.currentTarget.getBoundingClientRect();
          const x = e.clientX - box.left, y = e.clientY - box.top;
          if (x < GUTTER && y >= layout.specTop && y < layout.lyrTop) {
            pitch.current = { ...fittedPitch.current };
            dirty.current = true;
            return;
          }
          if (tool !== "select" && tool !== "knife") return;
          const hit = hitTest(x, y);
          if (hit.zone === "lyrics" && props.onInlineEdit) {
            const picked = lyricAt(x, y);
            if (!picked || (tool === "knife" && hit.mora === undefined)) {
              const [start, end] = gapAt(xToT(x));
              if (start > 0 && end < duration && end > start) {
                onSelection([start, end]);
                props.onInlineEdit({ kind: "insert", start, end });
              }
            } else if (tool === "select") props.onInlineEdit({ ...picked, kind: picked.mi == null ? "surface" : "reading" });
          } else if (tool === "select" && hit.zone === "lyrics" && props.onEditReading) {
            const picked = lyricAt(x, y);
            if (picked) props.onEditReading(picked.ti);
          } else if (tool === "select" && hit.zone === "lane" && hit.region) props.onEditRegion?.(hit.region.id);
        }}
        onPointerCancel={(e) => {
          touches.current.delete(e.pointerId);
          if (!touches.current.size) pinch.current = null;
          tempRegion.current = null;
          drag.current = null;
          boundary.current = null;
          props.onCancelEdit?.();
          dirty.current = true;
        }}
        onPointerUp={onPointerUp}
        onContextMenu={(e) => e.preventDefault()}
      />
      {props.inlineEdit && <div ref={editorRef} className="inline-lyric">{props.inlineEditor}</div>}
      {pages > 1 && <div className="lane-pager" style={{ height: PAGER_H }}>
        <span>Technique lanes {page * layout.capacity + 1}–{Math.min((page + 1) * layout.capacity, allLanes.length)} of {allLanes.length}</span>
        <button className="icon" aria-label="Previous technique lanes" disabled={!page} onClick={() => setLanePage(page - 1)}><ChevronLeft size={14} /></button>
        <button className="icon" aria-label="Next technique lanes" disabled={page + 1 >= pages} onClick={() => setLanePage(page + 1)}><ChevronRight size={14} /></button>
      </div>}
      <Overview
        peaks={player.peaks}
        duration={duration}
        view={() => [view.current.t0, view.current.t0 + plotW / view.current.pps]}
        onNavigate={(t) => {
          view.current.t0 = t - plotW / view.current.pps / 2;
          clampView();
          dirty.current = true;
        }}
      />
    </div>
  );
});
