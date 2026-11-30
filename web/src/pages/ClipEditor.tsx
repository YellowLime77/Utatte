import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, waitForJob } from "../api";
import { playPause, playWithContext, usePlayer } from "../audio";
import {
  ArrowUpRight,
  Check,
  CheckCheck,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Eraser,
  Eye,
  EyeOff,
  Flag,
  Hand,
  Headphones,
  ListMusic,
  LoaderCircle,
  MapPin,
  MicVocal,
  MousePointer2,
  PanelBottom,
  PanelLeft,
  PanelRight,
  Pencil,
  Plus,
  Redo2,
  Repeat2,
  Save,
  ScanSearch,
  Scissors,
  Search,
  Settings2,
  SlidersHorizontal,
  Trash2,
  TriangleAlert,
  Undo2,
  WandSparkles,
  X,
} from "lucide-react";
import { EventList, searchText, useEventRows, visibleEvents, type ReviewOrder } from "../components/EventList";
import { LabelEditor } from "../components/LabelEditor";
import { WordEditor, WordList, type WordField } from "../components/WordEditor";
import { InlineLyricEditor } from "../components/InlineLyricEditor";
import { applyLyricEdit, cutLyric, silenceLyrics, type LyricEdit, type LyricInterval, type Range } from "../lyricEdits";
import { StudioGuide } from "../components/StudioGuide";
import { wordSpan } from "../wordTiming";
import { LanguageSelect, ScriptSelect } from "../components/LyricLanguage";
import { HidePanel, Pane, StudioWorkspace, useStudioLayout, type Panel } from "../components/StudioWorkspace";
import { Popover } from "../components/Popover";
import { clipContext, clipTitle, flattenMorae, lyricScript, timecode, type Script } from "../notation";
import { Transport } from "../components/Transport";
import { fmtDuration, useKeys, usePoll, usePreference } from "../hooks";
import { Timeline, type TimelineHandle } from "../timeline/Timeline";
import type {
  AnalysisData,
  Clip,
  ClipStatus,
  LabelDef,
  LyricLanguage,
  LyricToken,
  ModelMeta,
  Project,
  Region,
  Spectrogram,
} from "../types";

interface Snapshot {
  anns: Region[];
  sugg: Region[];
  lyrics: LyricToken[];
  lyricsText?: string;
}

const uid = () => Math.random().toString(36).slice(2, 12);
const r3 = (x: number) => Math.round(x * 1000) / 1000;

type Tool = "select" | "draw" | "knife" | "erase" | "pan";
// Cubase-style tool keys on the number row (not the numpad).
const toolKeys: Record<string, Tool> = { Digit1: "select", Digit2: "select", Digit3: "knife", Digit5: "erase", Digit8: "draw" };
const toolOrder: Tool[] = ["select", "knife", "erase", "draw", "pan"];
const LYRICS_PASS = "lyrics";

export function ClipEditor() {
  const { pid, cid } = useParams();
  const nav = useNavigate();
  const [project, setProject] = useState<Project | null>(null);
  const [clip, setClip] = useState<Clip | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisData | null>(null);
  const [spec, setSpec] = useState<Spectrogram | null>(null);
  const [anns, setAnns] = useState<Region[]>([]);
  const [sugg, setSugg] = useState<Region[]>([]);
  const [lyrics, setLyrics] = useState<LyricToken[]>([]);
  const [lyricsText, setLyricsText] = useState("");
  const [language, setLanguage] = useState<LyricLanguage>("ja");
  const [meta, setMeta] = useState<{
    name: string;
    singer: string;
    song: string;
    status: ClipStatus;
    reviewed: string[];
    review_range: [number, number] | null;
    test_set: boolean;
  }>({ name: "", singer: "", song: "", status: "new", reviewed: [], review_range: null, test_set: false });
  const [timeSelection, setTimeSelection] = useState<Range | null>(null);
  const [picks, setPicks] = useState<LyricInterval[]>([]);
  const pickAnchor = useRef<LyricInterval | null>(null);
  const lastPick = useRef<LyricInterval | null>(null);
  const [inlineEdit, setInlineEdit] = useState<LyricEdit | null>(null);
  const [inlineFeedback, setInlineFeedback] = useState("");
  const inlineRef = useRef(inlineEdit);
  inlineRef.current = inlineEdit;
  const pickedRanges = useMemo(() => picks.map((p): Range => [p.start, p.end]), [picks]);
  const selection: Range | null = picks.length ? [Math.min(...picks.map(p => p.start)), Math.max(...picks.map(p => p.end))] : timeSelection;
  function setSelection(range: Range | null) {
    setTimeSelection(range && r3(range[1]) > r3(range[0]) ? range : null);
    setPicks([]);
    pickAnchor.current = null;
    lastPick.current = null;
  }
  const [inPoint, setInPoint] = useState<number | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [models, setModels] = useState<ModelMeta[]>([]);
  const [suggestSource, setSuggestSource] = useState("rules");
  const [jobMsg, setJobMsg] = useState<string | null>(null);
  const [saveState, setSaveState] = useState<"saved" | "dirty" | "saving" | "error">("saved");
  const [view, setView] = usePreference("utatte.studio.layers", { spec: true, pitch: true, notes: true, contrast: 1 });
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [tool, setTool] = useState<Tool>("select");
  const [activeLabel, setActiveLabel] = usePreference("utatte.studio.tool." + pid, "vibrato");
  // Work one thing per listen: the lyrics (sound and timing of each syllable),
  // then one technique at a time. Solo hides everything but the current pass.
  const [lyricPass, setLyricPass] = usePreference("utatte.studio.lyric-pass." + pid, true);
  const [solo, setSolo] = usePreference("utatte.studio.solo", true);
  const [audition, setAudition] = usePreference("utatte.studio.audition", true);
  const [findAdlibs, setFindAdlibs] = usePreference("utatte.studio.align-adlibs", true);
  const [library, setLibrary] = useState<"edit" | "new" | null>(null);
  const workspace = useStudioLayout();
  const [tab, setTab] = useState<"annotations" | "lyrics" | "suggestions">(lyricPass ? "lyrics" : "annotations");
  const [eventFilter, setEventFilter] = useState("");
  const [reviewOrder, setReviewOrder] = useState<ReviewOrder>("time");
  const [wordEdit, setWordEdit] = useState<{ index: number; field: WordField; unit: number | null } | null>(null);
  const [focusRegion, setFocusRegion] = useState<string | null>(null);
  const regionStart = useRef<HTMLInputElement>(null);
  const sourceOnFocus = useRef("");
  const [query, setQuery] = useState("");
  const [help, setHelp] = useState(false);
  const [follow, setFollow] = usePreference("utatte.studio.follow", true);
  const [tracks, setTracks] = usePreference<"used" | "all" | "off">("utatte.studio.tracks", "used");
  const [preferredScript, setScript] = usePreference<Script>("utatte.studio.script", "original");
  const script = lyricScript(preferredScript, language);
  const [pitchHeight, setPitchHeight] = usePreference("utatte.studio.pitch-height", 215);
  const [busy, setBusy] = useState(false);
  const [task, setTask] = useState<"align" | "detect" | null>(null);
  const [loadError, setLoadError] = useState("");
  const past = useRef<Snapshot[]>([]);
  const future = useRef<Snapshot[]>([]);
  const dragOrigin = useRef<Snapshot | null>(null);
  const savedPayload = useRef<Record<string, unknown> | null>(null);
  const pending = useRef<Promise<boolean>>(Promise.resolve(true));
  const queuedWrites = useRef(0);
  const tl = useRef<TimelineHandle>(null);
  const player = usePlayer(pid && cid ? api.clipAudioUrl(pid, cid) : null);

  const labels: LabelDef[] = project?.labels ?? [];
  const labelById = useMemo(() => Object.fromEntries(labels.map((l) => [l.id, l])), [labels]);
  const passLabel: LabelDef | null = lyricPass ? null : labelById[activeLabel] ?? labels[0] ?? null;
  const passId = passLabel?.id ?? LYRICS_PASS;
  const passOrder = useMemo(() => [LYRICS_PASS,
    ...labels.filter(l => l.category === "pitch").map(l => l.id),
    ...labels.filter(l => l.category !== "pitch").map(l => l.id)], [labels]);
  const shownHidden = useMemo(
    () => (solo ? new Set(labels.filter(l => l.id !== passLabel?.id).map(l => l.id)) : hidden),
    [solo, labels, passLabel?.id, hidden],
  );
  const matchingLabels = useMemo(() => {
    const term = searchText(query);
    return labels.filter(l => searchText([l.name, l.name_ja].join(" ")).includes(term));
  }, [labels, query]);

  // ---------------------------------------------------------------- loading
  useEffect(() => {
    if (!pid || !cid) return;
    let live = true;
    savedPayload.current = null;
    past.current = [];
    future.current = [];
    setAnalysis(null);
    setSpec(null);
    setSelection(null);
    setSelectedId(null);
    api
      .project(pid)
      .then((p) => {
        if (live) {
          setProject(p);
          setActiveLabel((id) => (p.labels.some((l) => l.id === id) ? id : (p.labels[0]?.id ?? "")));
        }
      })
      .catch((e) => live && setLoadError(String(e)));
    api.models().then((ms) => setModels(ms.filter((m) => m.ready && m.status === "ready")));
    api
      .clip(pid, cid)
      .then((c) => {
        if (!live) return;
        localStorage.setItem("utatte.lastClip", location.pathname);
        setClip(c);
        setAnns(c.annotations ?? []);
        setSugg(c.suggestions ?? []);
        setLyrics(c.lyrics ?? []);
        setLyricsText(c.lyrics_text ?? "");
        setLanguage(c.language ?? "ja");
        setMeta({
          name: c.name,
          singer: c.singer,
          song: c.song,
          status: c.status,
          reviewed: c.reviewed ?? [],
          review_range: c.review_range,
          test_set: c.test_set ?? false,
        });
        setSaveState("saved");
        savedPayload.current = {
          annotations: c.annotations ?? [],
          suggestions: c.suggestions ?? [],
          lyrics: c.lyrics ?? [],
          lyrics_text: c.lyrics_text ?? "",
          language: c.language ?? "ja",
          name: c.name,
          singer: c.singer,
          song: c.song,
          status: c.status,
          reviewed: c.reviewed ?? [],
          review_range: c.review_range ?? null,
          test_set: c.test_set ?? false,
        };
      })
      .catch((e) => live && setLoadError(String(e)));
    return () => {
      live = false;
    };
  }, [pid, cid]);

  usePoll(
    async () => {
      if (!pid || !cid) return;
      const c = await api.clip(pid, cid);
      if (c.analysis_ready) setClip((old) => (old ? { ...old, analysis_ready: true } : c));
      else setJobMsg(c.analysis_job?.message || "analysing…");
    },
    1000,
    !!clip && !clip.analysis_ready,
  );

  useEffect(() => {
    if (pid && cid && clip?.analysis_ready && !analysis) {
      setJobMsg(null);
      api.clipAnalysis(pid, cid).then(setAnalysis);
      api.clipSpectrogram(pid, cid).then(setSpec);
    }
  }, [clip?.analysis_ready, analysis, pid, cid]);

  // ---------------------------------------------------------------- saving
  const payload = useMemo<Record<string, unknown>>(
    () => ({ annotations: anns, suggestions: sugg, lyrics, lyrics_text: lyricsText, language, ...meta }),
    [anns, sugg, lyrics, lyricsText, language, meta],
  );
  const latest = useRef(payload);
  latest.current = payload;
  const saveNow = useCallback(() => {
    if (!pid || !cid || !savedPayload.current) return Promise.resolve(true);
    const next = latest.current;
    const write = async () => {
      const baseline = savedPayload.current!;
      const changed = Object.fromEntries(
        Object.entries(next).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(baseline[k])),
      );
      if (!Object.keys(changed).length) {
        if (latest.current === next) setSaveState("saved");
        return true;
      }
      setSaveState("saving");
      try {
        const expected = Object.fromEntries(Object.keys(changed).map((k) => [k, baseline[k]]));
        await api.updateClip(pid, cid, { ...changed, expected, clear_review_range: changed.review_range === null });
        savedPayload.current = next;
        setSaveState(latest.current === next ? "saved" : "dirty");
        return true;
      } catch (e) {
        setSaveState("error");
        setJobMsg(String(e));
        return false;
      }
    };
    queuedWrites.current++;
    pending.current = pending.current.then(write, write).finally(() => { queuedWrites.current--; });
    return pending.current;
  }, [pid, cid]);
  useEffect(() => {
    if (!clip || !savedPayload.current) return;
    if (!queuedWrites.current && JSON.stringify(payload) === JSON.stringify(savedPayload.current)) {
      setSaveState("saved");
      return;
    }
    setSaveState("dirty");
    if (dragOrigin.current) return;
    const timer = setTimeout(saveNow, 450);
    return () => clearTimeout(timer);
  }, [clip, payload, saveNow]);
  useEffect(
    () => () => {
      void saveNow();
    },
    [saveNow],
  );

  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      if (saveState !== "saved") e.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [saveState]);

  // ---------------------------------------------------------------- history
  const snap = (): Snapshot => ({ anns, sugg, lyrics });
  const commit = (next: Partial<Snapshot>, origin?: Snapshot) => {
    past.current.push(origin ?? (next.lyricsText === undefined ? snap() : { ...snap(), lyricsText }));
    if (past.current.length > 300) past.current.shift();
    future.current = [];
    if (next.anns) setAnns(next.anns);
    if (next.sugg) setSugg(next.sugg);
    if (next.lyrics) {
      setLyrics(next.lyrics);
      setSelection(null);
      setInlineEdit(null);
    }
    if (next.lyricsText !== undefined) setLyricsText(next.lyricsText);
  };
  const currentCommit = useRef(commit);
  currentCommit.current = commit;
  const undo = () => {
    const prev = past.current.pop();
    if (!prev) return;
    if (prev.lyrics !== lyrics) { setSelection(null); setInlineEdit(null); }
    future.current.push(prev.lyricsText === undefined ? snap() : { ...snap(), lyricsText });
    setAnns(prev.anns);
    setSugg(prev.sugg);
    setLyrics(prev.lyrics);
    if (prev.lyricsText !== undefined) setLyricsText(prev.lyricsText);
  };
  const redo = () => {
    const nxt = future.current.pop();
    if (!nxt) return;
    if (nxt.lyrics !== lyrics) { setSelection(null); setInlineEdit(null); }
    past.current.push(nxt.lyricsText === undefined ? snap() : { ...snap(), lyricsText });
    setAnns(nxt.anns);
    setSugg(nxt.sugg);
    setLyrics(nxt.lyrics);
    if (nxt.lyricsText !== undefined) setLyricsText(nxt.lyricsText);
  };

  // ---------------------------------------------------------------- edits
  const addTechnique = (label: string, ranges: Range[]) => {
    const added: Region[] = [];
    const byTime = new Map(anns.filter(r => r.label === label).map(r => [`${r3(r.start)}/${r3(r.end)}`, r.id]));
    let lastId: string | undefined;
    for (const [a, b] of ranges) {
      const start = r3(a), end = r3(b);
      if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start || start < 0) continue;
      const key = `${start}/${end}`;
      const existing = byTime.get(key);
      if (existing) { lastId = existing; continue; }
      lastId = uid();
      byTime.set(key, lastId);
      added.push({ id: lastId, label, start, end, source: "manual" });
    }
    if (!lastId) return;
    if (added.length) commit({ anns: [...anns, ...added] });
    setTab("annotations");
    setEventFilter("");
    setInPoint(null);
    if (hidden.has(label)) setHidden(new Set([...hidden].filter(id => id !== label)));
    if (solo && label !== passLabel?.id) {
      setJobMsg(`Added ${labelById[label]?.name.split(" (")[0] ?? "annotation"} · hidden while Solo is on (S shows everything)`);
      setSelectedId(null);
    } else setSelectedId(lastId);
    if (!meta.reviewed.includes(label) && meta.status !== "done")
      setMeta((m) => ({
        ...m,
        reviewed: [...m.reviewed, label],
        status: m.status === "new" ? "in_progress" : m.status,
      }));
    else if (meta.status === "new") setMeta((m) => ({ ...m, status: "in_progress" }));
  };
  const changeRegion = (id: string, start: number, end: number, done: boolean) => {
    if (
      !Number.isFinite(start) ||
      !Number.isFinite(end) ||
      start < 0 ||
      r3(end) <= r3(start) ||
      end > (analysis?.duration ?? clip?.duration ?? Infinity) + 0.001
    )
      return;
    if (!dragOrigin.current) dragOrigin.current = snap();
    const upd = (list: Region[]) => list.map((r) => (r.id === id ? { ...r, start: r3(start), end: r3(end) } : r));
    const isSugg = sugg.some((s) => s.id === id);
    if (done) {
      const origin = dragOrigin.current;
      dragOrigin.current = null;
      const original = (isSugg ? origin.sugg : origin.anns).find(r => r.id === id);
      if (original?.start === r3(start) && original.end === r3(end)) return;
      commit(isSugg ? { sugg: upd(sugg) } : { anns: upd(anns) }, origin);
    } else if (isSugg) setSugg(upd(sugg));
    else setAnns(upd(anns));
  };
  const lyricsChange = (tokens: LyricToken[]) =>
    commit({ lyrics: tokens.map(t => ({ ...t, ...wordSpan(t) })) });
  const syllables = useMemo(() => flattenMorae(lyrics), [lyrics]);
  const words = useMemo(() => lyrics.flatMap((t, ti) => {
    const { start, end } = wordSpan(t);
    return start != null && end != null ? [{ ti, mi: null, start, end }] : [];
  }), [lyrics]);
  function pickLyric(interval: LyricInterval, extend: boolean, toggle: boolean) {
    const anchor = pickAnchor.current;
    let next: LyricInterval[];
    if (extend && anchor) {
      const start = Math.min(anchor.start, interval.start), end = Math.max(anchor.end, interval.end);
      next = (interval.mi == null ? words : syllables).filter(u => u.end > start && u.start < end);
    } else if (toggle) {
      const already = picks.some(p => p.ti === interval.ti && p.mi === interval.mi);
      next = picks.filter(p => !(p.ti === interval.ti && (p.mi == null || interval.mi == null || p.mi === interval.mi)));
      if (!already) next.push(interval);
    } else next = [interval];
    if (!extend || !anchor) pickAnchor.current = interval;
    lastPick.current = next.length ? interval : null;
    setPicks(next);
    setTimeSelection(null);
    setSelectedId(null);
    setInPoint(null);
    setJobMsg(null);
  }
  function openInline(edit: LyricEdit) {
    if (busy) return;
    player.pause();
    setInlineFeedback("");
    setInlineEdit(edit);
    setSelectedId(null);
  }
  function cut(unit: LyricInterval, from: number, to: number) {
    if (busy || unit.mi == null) return;
    const next = cutLyric(lyrics, unit, from, to);
    if (next === lyrics) return;
    player.pause();
    commit({ lyrics: next });
    // Select the right-hand piece when both survive, ready to rename with F2.
    const mi = unit.mi + next[unit.ti].morae.length - lyrics[unit.ti].morae.length;
    const piece = next[unit.ti].morae[mi];
    pickLyric({ ti: unit.ti, mi, start: piece.start!, end: piece.end! }, false, false);
    player.seek(Math.min(from, to));
  }
  // Deleting lyrics leaves their time as silence; the neighbours keep their timing.
  function silence(units: LyricInterval[]) {
    if (busy || !units.length) return;
    const next = silenceLyrics(lyrics, units);
    if (next === lyrics) return;
    const words = units.filter(p => p.mi == null).length;
    const gone = flattenMorae(lyrics).length - flattenMorae(next).length;
    player.pause();
    commit({ lyrics: next });
    player.seek(Math.min(...units.map(p => p.start)));
    const what = words && words === units.length
      ? `${words} word${words === 1 ? "" : "s"}`
      : `${gone} syllable${gone === 1 ? "" : "s"}`;
    setJobMsg(`Deleted ${what} · that time is now silence · Ctrl+Z restores it`);
  }
  function chooseTool(next: Tool) {
    if (next === "knife" && busy) return;
    if (next === "draw" && !passLabel) {
      setJobMsg("Draw adds the pass technique · press ↓ to pick a technique pass first");
      return;
    }
    setTool(next);
    if (next !== "select") {
      setInPoint(null);
      setJobMsg(null);
    }
    tl.current?.focus();
  }
  function choosePass(id: string) {
    const toLyrics = id === LYRICS_PASS;
    if (!toLyrics && !labelById[id]) return;
    if (!toLyrics) setActiveLabel(id);
    setLyricPass(toLyrics);
    setInPoint(null);
    setJobMsg(null);
    if (toLyrics && tool === "draw") setTool("select");
    if (selected && (toLyrics || (solo && selected.label !== id))) setSelectedId(null);
    setEventFilter("");
    setTab(toLyrics ? "lyrics" : sugg.some(s => s.label === id) ? "suggestions" : "annotations");
  }
  function stepPass(direction: number) {
    const next = passOrder[passOrder.indexOf(passId) + direction];
    if (next) choosePass(next);
  }
  // Marks the technique reviewed for this clip and moves to the next one still to do.
  function finishPass() {
    const name = passLabel ? passLabel.name.split(" (")[0] : "Lyrics";
    const reviewed = new Set(meta.status === "done" ? labels.map(l => l.id) : meta.reviewed);
    if (passLabel && !reviewed.has(passLabel.id)) {
      reviewed.add(passLabel.id);
      setMeta(m => ({ ...m, reviewed: [...new Set([...m.reviewed, passLabel.id])], status: m.status === "new" ? "in_progress" : m.status }));
    }
    const i = passOrder.indexOf(passId);
    const next = [...passOrder.slice(i + 1), ...passOrder.slice(1, Math.max(1, i))].find(id => id !== LYRICS_PASS && !reviewed.has(id));
    const start = meta.review_range?.[0] ?? 0;
    player.pause();
    player.seek(start);
    tl.current?.centerOn(start);
    setSelection(null);
    setSelectedId(null);
    if (next) {
      choosePass(next);
      setJobMsg(`${name} pass finished · now listening for ${labelById[next].name.split(" (")[0]}`);
    } else setJobMsg(`${name} pass finished · every technique is reviewed, so set the clip to Done when you’re happy`);
  }
  function stepLyric(forward: boolean, extend: boolean) {
    const current = lastPick.current;
    const intervals = current?.mi === null ? words : syllables;
    const i = current ? intervals.findIndex(p => p.ti === current.ti && p.mi === current.mi) : -1;
    const at = player.time();
    const next = i >= 0 ? intervals[i + (forward ? 1 : -1)] : forward
      ? intervals.find(p => p.end > at) : intervals.filter(p => p.start <= at).at(-1);
    if (!next) return;
    pickLyric(next, extend, false);
    if (audition && !extend) player.playRange(next.start, next.end);
    else player.seek(next.start);
    const view = tl.current?.view();
    if (view && (next.start < view.t0 || next.end > view.t1)) tl.current?.centerOn((next.start + next.end) / 2);
  }
  useEffect(() => () => { inlineRef.current = null; }, []);
  async function saveInline(value: string, advance: boolean, focusTrack: boolean) {
    if (!inlineEdit) return;
    const result = await applyLyricEdit(lyrics, lyricsText, language, inlineEdit, value);
    if (inlineRef.current !== inlineEdit) return;
    if (latest.current.lyrics !== lyrics || latest.current.lyrics_text !== lyricsText || latest.current.language !== language)
      throw new Error("The lyrics changed during this edit. Reopen the syllable to edit the current version.");
    if (result.lyrics !== lyrics) currentCommit.current(result);
    if (advance && (inlineEdit.kind === "reading" || inlineEdit.kind === "surface")) {
      const next = flattenMorae(result.lyrics).find(m => m.start >= inlineEdit.end && (inlineEdit.kind === "reading" || m.ti > inlineEdit.ti));
      if (next) {
        const target = inlineEdit.kind === "reading" ? next :
          { ...next, mi: null, end: wordSpan(result.lyrics[next.ti]).end! };
        setInlineEdit({ ...target, kind: inlineEdit.kind });
        setPicks([target]);
        pickAnchor.current = target;
        lastPick.current = target;
        const view = tl.current?.view();
        if (view && (next.start < view.t0 || next.start >= view.t1)) tl.current?.centerOn(next.start);
        return;
      }
    }
    setInlineEdit(null);
    if (result.lyrics !== lyrics) {
      const affected = inlineEdit.kind === "surface" ? [inlineEdit] : flattenMorae(result.lyrics)
        .filter(m => m.start >= inlineEdit.start && m.end <= inlineEdit.end && (inlineEdit.kind === "insert" || m.ti === inlineEdit.ti));
      setTimeSelection(null);
      setPicks(affected);
      pickAnchor.current = affected[0] ?? null;
      lastPick.current = affected.at(-1) ?? null;
      if (result.sourceDiverged)
        setJobMsg("Timed lyrics updated. The source text has separate edits.");
    }
    if (focusTrack) tl.current?.focus();
  }
  const accept = (ids: string[]) => {
    const requested = new Set(ids);
    const take = sugg.filter((s) => requested.has(s.id) && s.end > s.start);
    if (!take.length) return;
    const accepted = new Set(take.map(s => s.id));
    const newAnns = take.map((s) => ({ ...s, id: uid(), source: `accepted:${s.source ?? "model"}` }));
    commit({ anns: [...anns, ...newAnns], sugg: sugg.filter((s) => !accepted.has(s.id)) });
    const labs = new Set(take.map((s) => s.label));
    if (meta.status !== "done")
      setMeta((m) => ({
        ...m,
        reviewed: [...new Set([...m.reviewed, ...labs])],
        status: m.status === "new" ? "in_progress" : m.status,
      }));
  };
  const relabel = (id: string, label: string) => {
    if (anns.some((a) => a.id === id)) commit({ anns: anns.map((a) => (a.id === id ? { ...a, label } : a)) });
    else commit({ sugg: sugg.map((s) => (s.id === id ? { ...s, label } : s)) });
  };

  const runSuggest = async () => {
    if (!pid || !cid || busy) return;
    setBusy(true);
    setTask("detect");
    try {
      setJobMsg("Detecting techniques…");
      const job = await api.suggest(pid, cid, suggestSource === "rules" ? null : suggestSource);
      const done = await waitForJob(job.id, (j) => setJobMsg(j.message || j.status));
      const existing = new Set(anns.map((a) => `${a.label}:${a.start.toFixed(2)}`));
      const fresh = (done.result.suggestions as Region[]).filter(
        (s) => !existing.has(`${s.label}:${s.start.toFixed(2)}`),
      );
      if (savedPayload.current)
        savedPayload.current = { ...savedPayload.current, suggestions: done.result.suggestions };
      commit({ sugg: fresh });
      setJobMsg(fresh.length
        ? `${fresh.length} suggestion${fresh.length === 1 ? "" : "s"} to review · Enter accepts · Delete rejects`
        : "No new suggestions found.");
    } catch (e) {
      setJobMsg(String(e));
    } finally {
      setBusy(false);
      setTask(null);
    }
  };
  const runAlign = async () => {
    if (!pid || !cid || busy) return;
    setBusy(true);
    setTask("align");
    try {
      setJobMsg("Aligning lyrics to the audio… The first run downloads the aligners (about 3 GB).");
      if (!(await saveNow())) return;
      const job = await api.alignClip(pid, cid, lyricsText, language, findAdlibs);
      const done = await waitForJob(job.id, (j) => setJobMsg(j.message || j.status));
      if (savedPayload.current)
        savedPayload.current = { ...savedPayload.current, lyrics: done.result.lyrics, lyrics_text: lyricsText };
      commit({ lyrics: done.result.lyrics });
      setJobMsg("Lyrics aligned · Drag a syllable edge in the lyrics track to adjust it.");
    } catch (e) {
      setJobMsg(String(e));
    } finally {
      setBusy(false);
      setTask(null);
    }
  };

  // ---------------------------------------------------------------- keys
  const selected = anns.find((a) => a.id === selectedId) ?? sugg.find((s) => s.id === selectedId) ?? null;
  const selectedIsSugg = !!selected && sugg.some((s) => s.id === selected.id);
  const chosenRange: Range | null = selection ?? (selected && selected.end > selected.start ? [selected.start, selected.end] : null);
  const eventRows = useEventRows(tab === "suggestions" ? sugg : anns, labelById, lyrics);
  const items = useMemo(() => visibleEvents(eventRows, shownHidden, eventFilter, tab === "suggestions" ? reviewOrder : "time"),
    [eventRows, shownHidden, eventFilter, tab, reviewOrder]);
  const selectedIndex = items.findIndex(row => row.region.id === selectedId);
  useEffect(() => {
    if (selected && tab !== "lyrics" && selectedIsSugg === (tab === "suggestions") && selectedIndex < 0) {
      setSelectedId(null);
    }
  }, [selected, tab, selectedIsSugg, selectedIndex]);
  const changeTab = (next: typeof tab) => {
    if (next === tab) return;
    setTab(next);
    setEventFilter("");
    if (next !== "lyrics" && selected && (next === "suggestions") !== selectedIsSugg) setSelectedId(null);
  };
  const choose = (r: Region, play = false) => {
    setSelection(null);
    setInPoint(null);
    setSelectedId(r.id);
    if (tab === "lyrics") setTab("annotations");
    if (play && r.end > r.start) player.playRange(r.start, r.end);
    else player.seek(r.start);
    tl.current?.centerOn((r.start + r.end) / 2);
  };
  const stepEvent = (direction: number) => {
    const index = selectedIndex < 0 ? (direction > 0 ? 0 : items.length - 1) : selectedIndex + direction;
    if (items[index]) choose(items[index].region, audition);
  };
  const reviewSelected = (keep: boolean) => {
    if (!selected || !selectedIsSugg || (keep && selected.end <= selected.start)) return;
    setJobMsg(null);
    if (keep) accept([selected.id]);
    else commit({ sugg: sugg.filter(r => r.id !== selected.id) });
    const neighbor = selectedIndex < 0 ? undefined : items[selectedIndex + 1] ?? items[selectedIndex - 1];
    if (tab === "suggestions" && neighbor) {
      player.pause();
      choose(neighbor.region, audition);
    } else setSelectedId(null);
  };
  const deleteSelected = () => {
    if (!selected) return;
    if (selectedIsSugg) reviewSelected(false);
    else {
      commit({ anns: anns.filter(r => r.id !== selected.id) });
      setSelectedId(null);
    }
  };
  const reviewShown = (keep: boolean) => {
    if (tab !== "suggestions" || !items.length) return;
    setJobMsg(null);
    const ids = items.map(row => row.region.id);
    const shown = new Set(ids);
    if (keep) accept(ids);
    else commit({ sugg: sugg.filter(r => !shown.has(r.id)) });
    if (selectedId && shown.has(selectedId)) setSelectedId(null);
  };
  const markRange = (edge: "in" | "out") => {
    if (!player.ready) return;
    const now = r3(Math.min(player.time(), analysis?.duration ?? player.duration));
    if (edge === "in") {
      setInPoint(now);
      setSelection(null);
      setSelectedId(null);
    } else if (inPoint !== null && now !== inPoint) {
      const range: Range = [Math.min(inPoint, now), Math.max(inPoint, now)];
      setInPoint(null);
      // In a technique pass, I…O while listening marks the technique directly.
      if (passLabel) {
        addTechnique(passLabel.id, [range]);
        // Marked while listening: keep the pass flowing rather than selecting the new mark.
        if (player.playing) {
          setSelectedId(null);
          setJobMsg(`Added ${passName} · ${timecode(range[0], 2)}–${timecode(range[1], 2)} · Ctrl+Z undoes`);
        }
      }
      else setSelection(range);
    }
  };
  // Enter (or the Add button) gives the selection the pass technique.
  const addPass = () => {
    if (!passLabel || !chosenRange) return;
    addTechnique(passLabel.id, pickedRanges.length ? pickedRanges : [chosenRange]);
    setSelection(null);
  };
  const editRegion = (id: string) => {
    setInPoint(null);
    setSelectedId(id);
    setSelection(null);
    workspace.show("inspector", true);
    setFocusRegion(id);
  };
  useEffect(() => {
    if (focusRegion && regionStart.current) {
      regionStart.current.focus();
      regionStart.current.select();
      setFocusRegion(null);
    }
  }, [focusRegion]);
  const editWord = (index: number, field: WordField = "surface", unit: number | null = null, tokens = lyrics) => {
    if (busy) return;
    const { start } = unit == null ? wordSpan(tokens[index]) : tokens[index].morae[unit];
    player.pause();
    if (start != null) {
      player.seek(start);
      tl.current?.centerOn(start);
    }
    setWordEdit({ index, field, unit });
  };
  const cutAtPlayhead = (rest: boolean) => {
    const at = r3(player.time());
    const unit = syllables.find(m => m.start < at && at < m.end);
    if (unit) cut(unit, at, rest ? unit.end : at);
  };
  // Keys follow Cubase where the two overlap: number-row tools, I/O punch,
  // N/B next/previous event, ↑/↓ change track (here, the pass), S solo, G/H zoom.
  useKeys((ev) => {
    const k = ev.key.toLowerCase();
    if (inlineEdit) {
      if (ev.key === "Escape") setInlineEdit(null);
      return;
    }
    const mod = ev.ctrlKey || ev.metaKey;
    if (mod && k === "z") {
      ev.preventDefault();
      if (ev.shiftKey) redo();
      else undo();
      return;
    }
    if (mod && k === "y") {
      ev.preventDefault();
      redo();
      return;
    }
    if (mod && k === "s") {
      ev.preventDefault();
      saveNow();
      return;
    }
    if (mod && ev.key === "Enter") {
      ev.preventDefault();
      if (!ev.repeat) finishPass();
      return;
    }
    if (mod) return;
    if (ev.altKey) {
      if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") stepLyric(ev.key === "ArrowRight", ev.shiftKey);
      else if (k === "x") {
        if (!ev.repeat && !busy) cutAtPlayhead(false);
      } else return;
      ev.preventDefault();
      return;
    }
    // Numpad transport
    if (ev.code === "NumpadEnter") {
      ev.preventDefault();
      if (!player.playing) playPause(player, chosenRange);
      return;
    }
    if (ev.code === "Numpad0") return player.pause();
    if (ev.code === "NumpadDecimal") return player.seek(0);
    if (ev.code === "NumpadAdd" || ev.code === "NumpadSubtract")
      return player.seek(player.time() + (ev.code === "NumpadAdd" ? 1 : -1));
    const toolKey = ev.shiftKey ? undefined : toolKeys[ev.code];
    if (toolKey || ev.key === "F9" || ev.key === "F10") {
      ev.preventDefault();
      if (ev.repeat) return;
      if (toolKey) return chooseTool(toolKey);
      const options = toolOrder.filter(t => (t !== "draw" || passLabel) && (t !== "knife" || !busy));
      const i = Math.max(0, options.indexOf(tool));
      chooseTool(options[(i + (ev.key === "F10" ? 1 : options.length - 1)) % options.length]);
      return;
    }
    if (ev.key === "Enter") {
      ev.preventDefault();
      if (ev.repeat) return;
      if (tool === "knife") {
        if (!busy) cutAtPlayhead(ev.shiftKey);
      } else if (selectedIsSugg) reviewSelected(true);
      else if (!passLabel && picks.length === 1) openInline({ ...picks[0], kind: picks[0].mi === null ? "surface" : "reading" });
      else if (passLabel) addPass();
      return;
    }
    if (ev.key === "F2" && !selected && picks.length === 1) {
      ev.preventDefault();
      openInline({ ...picks[0], kind: picks[0].mi === null ? "surface" : "reading" });
    } else if (ev.key === "F2" && selected) {
      ev.preventDefault();
      editRegion(selected.id);
    } else if ((k === "i" || k === "o") && !ev.shiftKey) {
      if (!ev.repeat) markRange(k === "i" ? "in" : "out");
    } else if (ev.key === "?") setHelp(true);
    else if (ev.shiftKey && k === "z" && chosenRange) tl.current?.fitRange(...chosenRange);
    else if (ev.shiftKey && k === "f") tl.current?.fit();
    else if (ev.key === "ArrowUp" || ev.key === "ArrowDown") {
      ev.preventDefault();
      if (!ev.repeat) stepPass(ev.key === "ArrowDown" ? 1 : -1);
    } else if (k === "n" || k === "b") {
      if (passLabel) stepEvent(k === "n" ? 1 : -1);
      else stepLyric(k === "n", ev.shiftKey);
    } else if (ev.key === "[" || ev.key === "]") {
      ev.preventDefault();
      stepEvent(ev.key === "]" ? 1 : -1);
    } else if (k === "s" && !ev.shiftKey) setSolo(!solo);
    else if (k === "f") setFollow(!follow);
    else if (k === "g") tl.current?.zoomBy(1 / 1.5);
    else if (k === "h") tl.current?.zoomBy(1.5);
    else if (ev.code === "Space") {
      ev.preventDefault();
      // With a selection, play exactly that range; Shift plays on from the playhead instead.
      playPause(player, chosenRange, ev.shiftKey);
    } else if (k === "p" && chosenRange) playWithContext(player, chosenRange);
    else if (k === "l" || ev.key === "/") {
      ev.preventDefault();
      player.setLoop(player.loop ? null : chosenRange);
    } else if (ev.key === "Escape") {
      if (tool !== "select") chooseTool("select");
      setInPoint(null);
      setSelection(null);
      setSelectedId(null);
    } else if (ev.key === "Delete" || ev.key === "Backspace") {
      ev.preventDefault();
      if (ev.repeat) return;
      if (selected) deleteSelected();
      else if (picks.length) silence(picks);
    } else if (ev.key === "A" && ev.shiftKey) reviewShown(true);
    else if (ev.key === "ArrowLeft") player.seek(player.time() - (ev.shiftKey ? 0.1 : 1));
    else if (ev.key === "ArrowRight") player.seek(player.time() + (ev.shiftKey ? 0.1 : 1));
    else if (ev.key === "+" || ev.key === "=") tl.current?.zoomBy(1.5);
    else if (ev.key === "-") tl.current?.zoomBy(1 / 1.5);
    else if (ev.key === "Home") player.seek(0);
    else if (ev.key === "End") player.seek(player.duration);
  });

  // ---------------------------------------------------------------- neighbours
  const siblings = useMemo(() => (project?.clips ?? []).map((c) => c.id), [project]);
  const idx = cid ? siblings.indexOf(cid) : -1;
  const go = async (d: number) => {
    const target = siblings[idx + d];
    if (!target) return;
    if (!(await saveNow())) return;
    nav(`/annotate/${pid}/${target}`);
  };

  if (!pid || !cid) return null;
  if (loadError)
    return (
      <div className="page-state" role="alert">
        <TriangleAlert size={20} />
        <h1>This clip couldn’t be opened</h1>
        <p>{loadError}</p>
        <Link className="button" to={pid ? `/annotate/${pid}` : "/annotate"}>Back to the project</Link>
      </div>
    );
  if (!clip || !project)
    return (
      <div className="page-state">
        <LoaderCircle size={20} className="spin" />
        <p>Opening clip…</p>
      </div>
    );
  const duration = analysis?.duration || player.duration || clip.duration || 0;
  const reviewedSet = new Set(meta.status === "done" ? labels.map((l) => l.id) : meta.reviewed);
  const counts: Record<string, number> = {};
  for (const a of anns) counts[a.label] = (counts[a.label] ?? 0) + 1;

  const active = passLabel;
  const passName = passLabel ? passLabel.name.split(" (")[0] : "Lyrics & timing";
  const current = selected ? labelById[selected.label] : active;
  const setVisible = (id: string) => {
    const next = new Set(shownHidden);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    if (selected?.label === id && next.has(id)) setSelectedId(null);
    setHidden(next);
    if (solo) setSolo(false);
  };
  const showAll = () => {
    setHidden(new Set());
    setSolo(false);
  };
  // Annotate the selection with a technique other than the pass one.
  const addAs = (id: string) => {
    if (!chosenRange) return;
    addTechnique(id, pickedRanges.length ? pickedRanges : [chosenRange]);
    setSelection(null);
  };
  const removeRegion = (r: Region) => {
    if (sugg.some((s) => s.id === r.id)) commit({ sugg: sugg.filter((s) => s.id !== r.id) });
    else commit({ anns: anns.filter((a) => a.id !== r.id) });
    if (selectedId === r.id) setSelectedId(null);
  };
  const clearRange = () => {
    setInPoint(null);
    setSelection(null);
    setSelectedId(null);
  };
  const sole = picks.length === 1 ? picks[0] : null;
  const pickText = sole ? (sole.mi == null ? lyrics[sole.ti].surface : lyrics[sole.ti].morae[sole.mi].kana) : "";
  const pickNoun = picks.length > 1
    ? `${picks.length} lyric intervals`
    : sole ? (sole.mi == null ? "word" : "syllable") : "range";
  const silenceLabel = picks.length > 1 ? `Delete ${picks.length}` : sole?.mi == null ? "Delete word" : "Delete syllable";
  const songName = meta.song && meta.song !== meta.name ? meta.song.split("/").at(-1) : "";
  const setStatus = (status: ClipStatus) => setMeta({ ...meta, status });
  const passReviewed = !!passLabel && reviewedSet.has(passLabel.id);
  const passCount = passLabel ? counts[passLabel.id] ?? 0 : flattenMorae(lyrics).length;
  const passSuggestions = passLabel ? sugg.filter(s => s.label === passLabel.id).length : 0;
  const canAddPass = !!passLabel && !!chosenRange && !selectedIsSugg && selected?.label !== passLabel.id;
  const nextPassName = (() => {
    const i = passOrder.indexOf(passId);
    const id = [...passOrder.slice(i + 1), ...passOrder.slice(1, Math.max(1, i))]
      .find(id => id !== LYRICS_PASS && !reviewedSet.has(id) && id !== passLabel?.id);
    return id ? labelById[id]?.name.split(" (")[0] : null;
  })();

  // What the pass keys do right now.
  const passHint = !passLabel
    ? { kind: "lyrics", text: "Check each syllable’s sound and timing, one at a time." }
    : tool === "draw"
      ? { kind: "draw", text: `Drawing ${passName} · drag on the timeline` }
      : canAddPass
        ? { kind: "apply", text: `Enter adds ${passName} to the ${picks.length ? pickNoun : selected ? "selected event" : "selection"}` }
        : { kind: "idle", text: `Listen for ${passName} · I…O while playing, or select and press Enter` };

  const panelToggle = (panel: Panel, Icon: typeof PanelLeft, name: string) => (
    <button
      className="icon"
      aria-label={`${workspace.visible[panel] ? "Hide" : "Show"} ${name}`}
      title={`${workspace.visible[panel] ? "Hide" : "Show"} ${name}`}
      aria-pressed={workspace.visible[panel]}
      onClick={() => workspace.toggle(panel)}
    >
      <Icon size={16} />
    </button>
  );

  const statusText = inlineEdit
    ? inlineFeedback
    : inPoint !== null
      ? `Range starts at ${timecode(inPoint, 3)} · press O at the end${passLabel ? ` to add ${passName}` : ""}`
      : jobMsg ||
        (!clip.analysis_ready
          ? "Preparing audio…"
          : tool === "knife"
            ? `Knife · click a syllable to split it · drag through it to leave a rest · Enter cuts at the playhead · 1 returns to Select`
            : tool === "erase"
              ? "Erase · click an annotation to delete it, or a syllable to leave silence · 1 returns to Select"
              : selection
                ? passLabel
                  ? `${pickNoun[0].toUpperCase() + pickNoun.slice(1)} selected · Space plays it · Enter adds ${passName}`
                  : picks.length
                    ? `${pickNoun[0].toUpperCase() + pickNoun.slice(1)} selected · Space plays it · ${sole ? "Enter edits · " : ""}Del leaves silence`
                    : "Range selected · Space plays exactly this range · P adds context · L loops"
                : tool === "draw"
                  ? `Draw · ${passName} · drag across the technique’s duration`
                  : tool === "pan"
                    ? "Pan · drag to move through time"
                    : passLabel
                      ? `${passName} pass · I…O while listening · N/B steps through ${passName} · Ctrl+Enter finishes the pass · ? shows all keys`
                      : "Lyrics pass · N/B steps through the syllables and plays each · Enter edits · Del leaves silence · ? shows all keys");

  return (
    <div className="studio-shell">
      <header className="clip-header">
        <nav className="crumbs" aria-label="Breadcrumb">
          <Link to="/annotate">Projects</Link>
          <ChevronRight size={13} aria-hidden="true" />
          <Link to={`/annotate/${pid}`} title={project.name}>{project.name}</Link>
          <ChevronRight size={13} aria-hidden="true" />
        </nav>
        <div className="clip-heading">
          <h1 title={meta.name}>{clipTitle(meta.name)}</h1>
          <p>
            {[meta.singer || "Unknown singer", songName, clipContext(meta.name, meta.singer), duration ? fmtDuration(duration) : ""]
              .filter(Boolean)
              .join(" · ")}
          </p>
        </div>
        <span className="grow" />
        <button
          className={`save-state ${saveState}`}
          onClick={saveNow}
          title={saveState === "error" ? "Saving failed · click to retry (Ctrl+S)" : "Changes save automatically (Ctrl+S saves now)"}
        >
          {saveState === "saved" ? <CheckCheck size={14} /> : saveState === "error" ? <TriangleAlert size={14} /> : <Save size={14} />}
          {{ saved: "Saved", dirty: "Unsaved", saving: "Saving…", error: "Retry save" }[saveState]}
        </button>
        <label className={`status-select ${meta.status}`} title="Clip status · Done means every technique is fully annotated">
          <i aria-hidden="true" />
          <select aria-label="Clip status" value={meta.status} onChange={(e) => setStatus(e.target.value as ClipStatus)}>
            <option value="new">New</option>
            <option value="in_progress">In progress</option>
            <option value="done">Done</option>
          </select>
        </label>
        <button
          className="ghost-button"
          title="Open this clip in the Analyzer’s lyric sheet"
          disabled={busy}
          onClick={async () => {
            if (await saveNow()) nav(`/analyze/project/${pid}/${cid}`);
          }}
        >
          <ArrowUpRight size={15} /> <span>Analyzer</span>
        </button>
        <div className="clip-stepper" role="group" aria-label="Clips in this project">
          <button className="icon" aria-label="Previous clip" title="Previous clip" disabled={idx <= 0 || busy} onClick={() => go(-1)}>
            <ChevronLeft size={16} />
          </button>
          <span>
            {idx + 1} <small>of {siblings.length}</small>
          </span>
          <button
            className="icon"
            aria-label="Next clip"
            title="Next clip"
            disabled={idx < 0 || idx >= siblings.length - 1 || busy}
            onClick={() => go(1)}
          >
            <ChevronRight size={16} />
          </button>
        </div>
      </header>
      <StudioWorkspace layout={workspace}>
        <Pane panel="techniques">
          <aside className="palette" aria-label="Passes">
            <div className="pane-header">
              <h2>Passes</h2>
              <button
                className="icon"
                title="Edit technique types"
                aria-label="Edit technique types"
                onClick={() => setLibrary("edit")}
              >
                <Settings2 size={15} />
              </button>
              <HidePanel panel="techniques" />
            </div>
            <section className="pass-card" style={{ "--c": passLabel?.color ?? "var(--accent)" } as React.CSSProperties} aria-label="Current pass">
              <div className="pass-title">
                <span className="symbol-box" aria-hidden="true">{passLabel ? passLabel.symbol : <MicVocal size={15} />}</span>
                <div>
                  <small>{passReviewed ? "Current pass · reviewed" : "Current pass"}</small>
                  <strong>{passName}</strong>
                </div>
                <span className="pass-count" title={passLabel ? `${passCount} marked in this clip` : `${passCount} timed syllables`}>
                  {passCount}
                  {passSuggestions > 0 && <small> +{passSuggestions}</small>}
                </span>
              </div>
              <p className={`palette-mode ${passHint.kind}`} aria-live="polite">{passHint.text}</p>
              <div className="pass-actions">
                <button
                  className={solo ? "chosen" : ""}
                  aria-pressed={solo}
                  onClick={() => setSolo(!solo)}
                  title={solo ? "Show every technique again (S)" : "Show only this pass on the timeline and in the lists (S)"}
                >
                  Solo <kbd>S</kbd>
                </button>
                <button
                  onClick={finishPass}
                  title={`${passLabel ? `Tick ${passName} as reviewed for this clip and` : "Move on and"} start ${nextPassName ?? "the next pass"} (Ctrl+Enter)`}
                >
                  <Flag size={14} /> Finish pass
                </button>
              </div>
            </section>
            {labels.length > 7 && (
              <label className="search">
                <Search size={14} />
                <input
                  aria-label="Filter techniques"
                  placeholder="Filter techniques"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </label>
            )}
            <div className="tool-list">
              {!query && (
                <div className="tool-group">
                  <h3>Lyrics</h3>
                  <div className={`tool-entry ${!passLabel ? "current" : ""}`} style={{ "--c": "var(--accent)" } as React.CSSProperties}>
                    <button
                      className="tool-label"
                      aria-pressed={!passLabel}
                      onClick={() => choosePass(LYRICS_PASS)}
                      title="Lyrics & timing · check each syllable’s pronunciation and its edges"
                    >
                      <span className="symbol-box" aria-hidden="true"><MicVocal size={13} /></span>
                      <span className="tool-name">Lyrics &amp; timing</span>
                      {syllables.length > 0 && <span className="tool-count" title="Timed syllables">{syllables.length}</span>}
                    </button>
                  </div>
                </div>
              )}
              {(["pitch", "timbre"] as const).filter(category => matchingLabels.some(l => l.category === category)).map((category) => (
                <div key={category} className="tool-group">
                  <h3>{category === "pitch" ? "Pitch ornaments" : "Voice & timbre"}</h3>
                  {matchingLabels.filter(l => l.category === category)
                    .map((l) => {
                      const isPass = l.id === passLabel?.id;
                      const off = shownHidden.has(l.id);
                      return (
                        <div
                          className={`tool-entry ${isPass ? "current" : ""} ${isPass && tool === "draw" ? "armed" : ""} ${off ? (solo ? "soloed" : "muted") : ""}`}
                          key={l.id}
                          style={{ "--c": l.color } as React.CSSProperties}
                        >
                          <button
                            className="tool-label"
                            aria-pressed={isPass}
                            onClick={() => choosePass(l.id)}
                            title={[`${l.name} pass`, l.name_ja, l.description].filter(Boolean).join(" · ")}
                          >
                            <span className="symbol-box" aria-hidden="true">{l.symbol}</span>
                            <span className="tool-name">{l.name.split(" (")[0]}</span>
                            {counts[l.id] ? <span className="tool-count" title={`${counts[l.id]} in this clip`}>{counts[l.id]}</span> : null}
                            {reviewedSet.has(l.id) && <Check size={13} className="tool-done" aria-label="Reviewed" />}
                          </button>
                          <button
                            className="eye"
                            aria-label={`${off ? "Show" : "Hide"} ${l.name}`}
                            title={solo && !isPass
                              ? `Show ${l.name} too (turns Solo off)`
                              : `${off ? "Show" : "Hide"} ${l.name} on the timeline and in lists`}
                            aria-pressed={off}
                            onClick={() => setVisible(l.id)}
                          >
                            {off ? <EyeOff size={13} /> : <Eye size={13} />}
                          </button>
                        </div>
                      );
                    })}
                </div>
              ))}
              {!matchingLabels.length && <div className="tool-empty"><p>No techniques match “{query}”.</p>
                {query && <button onClick={() => setQuery("")}>Clear filter</button>}</div>}
            </div>
            <div className="palette-footer">
              <p className="hint"><kbd>↑</kbd> <kbd>↓</kbd> change pass</p>
              {shownHidden.size > 0 && (
                <button className="link-button" onClick={showAll}>
                  {solo ? "Show every technique" : `Show all (${shownHidden.size} hidden)`}
                </button>
              )}
              <button className="add-type" onClick={() => setLibrary("new")}>
                <Plus size={15} /> New technique type
              </button>
            </div>
          </aside>
        </Pane>
        <main className="arrangement">
          <div className="edit-bar" role="toolbar" aria-label="Editing tools">
            {panelToggle("techniques", PanelLeft, "pass list")}
            <div className="segmented tools" role="group" aria-label="Pointer tool">
              {(
                [
                  ["select", MousePointer2, "Select", "1", "Select (1) · drag a range, click lyrics, drag edges"],
                  ["knife", Scissors, "Knife", "3", "Knife (3) · click a syllable to split it, drag through it to leave a rest"],
                  ["erase", Eraser, "Erase", "5", "Erase (5) · click an annotation to delete it, or a lyric to leave silence"],
                  ["draw", Pencil, "Draw", "8", passLabel ? `Draw (8) · drag to add ${passName}` : "Draw (8) · pick a technique pass first"],
                  ["pan", Hand, "Pan", "", "Pan · drag to move through time (Alt-drag pans with any tool)"],
                ] as const
              ).map(([k, Icon, name, key, tip]) => (
                <button
                  key={k}
                  className={tool === k ? "chosen" : ""}
                  aria-pressed={tool === k}
                  aria-label={name}
                  aria-keyshortcuts={key || undefined}
                  disabled={(k === "knife" && busy) || (k === "draw" && !passLabel)}
                  onClick={() => chooseTool(k)}
                  title={tip}
                >
                  <Icon size={14} />
                  <span>{name}</span>
                  {key && <small className="tool-key" aria-hidden="true">{key}</small>}
                </button>
              ))}
            </div>
            <span className="divider" />
            <button className="icon" aria-label="Undo" title="Undo (Ctrl+Z)" disabled={!past.current.length} onClick={undo}>
              <Undo2 size={15} />
            </button>
            <button className="icon" aria-label="Redo" title="Redo (Ctrl+Y)" disabled={!future.current.length} onClick={redo}>
              <Redo2 size={15} />
            </button>
            <span className="divider" />
            {!workspace.visible.techniques && (
              <div className="pass-chip" style={{ "--c": passLabel?.color ?? "var(--accent)" } as React.CSSProperties}>
                <label className="pass-select" title="Current pass (↑ ↓)">
                  <span className="symbol-box" aria-hidden="true">{passLabel ? passLabel.symbol : <MicVocal size={13} />}</span>
                  <select aria-label="Current pass" value={passId} onChange={(e) => { choosePass(e.target.value); tl.current?.focus(); }}>
                    <option value={LYRICS_PASS}>Lyrics &amp; timing</option>
                    {(["pitch", "timbre"] as const).map((category) => (
                      <optgroup key={category} label={category === "pitch" ? "Pitch ornaments" : "Voice & timbre"}>
                        {labels.filter((l) => (l.category === "pitch") === (category === "pitch")).map((l) => (
                          <option key={l.id} value={l.id}>{l.name.split(" (")[0]}{reviewedSet.has(l.id) ? "  ✓" : ""}</option>
                        ))}
                      </optgroup>
                    ))}
                  </select>
                </label>
                <button className={`icon ${solo ? "chosen" : ""}`} aria-pressed={solo} aria-label="Solo the pass" title="Show only this pass (S)" onClick={() => setSolo(!solo)}>
                  <b className="solo-letter">S</b>
                </button>
                <button className="icon" aria-label="Finish pass" title={`Finish pass · start ${nextPassName ?? "the next pass"} (Ctrl+Enter)`} onClick={finishPass}>
                  <Flag size={14} />
                </button>
              </div>
            )}
            <div className={`range-tools ${inPoint !== null ? "marking" : ""} ${selection ? "has-range" : ""}`}>
              {canAddPass ? (
                <button className="primary add-pass" onClick={() => { addPass(); tl.current?.focus(); }}
                  title={`Add ${passName} to the ${picks.length ? pickNoun : selection ? "selection" : "selected event"} (Enter)`}>
                  <Plus size={14} /> <span className="label-text">{passName}</span>
                </button>
              ) : !passLabel && picks.length > 0 ? (
                <button className="ghost-button danger" onClick={() => silence(picks)} title="Delete and leave silence (Del)">
                  <Eraser size={14} /> <span className="label-text">{silenceLabel}</span>
                </button>
              ) : !selection ? (
                <button
                  className="mark-range"
                  disabled={!player.ready}
                  title={inPoint === null
                    ? "Start a range at the playhead (I)"
                    : `End at the playhead${passLabel ? ` and add ${passName}` : ""} (O)`}
                  onClick={() => markRange(inPoint === null ? "in" : "out")}
                >
                  <MapPin size={14} />
                  <span className="label-text">{inPoint === null ? "Mark in" : "Mark out"}</span>
                </button>
              ) : null}
              {selection && labels.length > 0 && (
                <select
                  className="range-picker"
                  aria-label="Add a technique to the selection"
                  title="Add a different technique to the selection"
                  value=""
                  onChange={(e) => {
                    addAs(e.target.value);
                    tl.current?.focus();
                  }}
                >
                  <option value="" disabled>{passLabel ? "Other…" : "Add technique…"}</option>
                  {labels.map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.symbol}  {l.name}
                    </option>
                  ))}
                </select>
              )}
              {(inPoint !== null || selection) && (
                <button className="icon" title="Clear range (Esc)" aria-label="Clear range" onClick={clearRange}>
                  <X size={14} />
                </button>
              )}
            </div>
            <span className="grow" />
            <Popover label={<span className="label-text">View</span>} icon={<SlidersHorizontal size={14} />} buttonClass="ghost-button" title="Timeline display settings">
              <div className="view-menu">
                <h3>Layers</h3>
                {(
                  [
                    ["spec", "Spectrogram"],
                    ["pitch", "Pitch contour"],
                    ["notes", "Note guides"],
                  ] as const
                ).map(([k, n]) => (
                  <label className="switch-row" key={k}>
                    {n}
                    <input type="checkbox" checked={view[k]} onChange={(e) => setView({ ...view, [k]: e.target.checked })} />
                  </label>
                ))}
                <label className="switch-row">
                  Follow playback <kbd>F</kbd>
                  <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} />
                </label>
                <label className="switch-row" title="N / B and Alt+← → play each syllable or event they land on">
                  Play each step
                  <input type="checkbox" checked={audition} onChange={(e) => setAudition(e.target.checked)} />
                </label>
                <h3>Display</h3>
                <label className="field">
                  Technique lanes
                  <select value={tracks} onChange={(e) => setTracks(e.target.value as typeof tracks)}>
                    <option value="used">Techniques in use</option>
                    <option value="all">All techniques</option>
                    <option value="off">None (overlays only)</option>
                  </select>
                </label>
                {language !== "en" && (
                  <label className="field">
                    Lyric script
                    <ScriptSelect language={language} value={script} onChange={setScript} />
                  </label>
                )}
                <label className="field">
                  <span className="field-row">Spectrogram contrast <output>{view.contrast.toFixed(1)}×</output></span>
                  <input
                    type="range"
                    min=".5"
                    max="2.5"
                    step=".1"
                    value={view.contrast}
                    onChange={(e) => setView({ ...view, contrast: +e.target.value })}
                  />
                </label>
                <label className="field">
                  <span className="field-row">Pitch track height <output>{pitchHeight}px</output></span>
                  <input
                    type="range"
                    min="125"
                    max="400"
                    step="5"
                    value={pitchHeight}
                    onChange={(e) => setPitchHeight(+e.target.value)}
                  />
                </label>
                <button className="link-button" onClick={workspace.reset}>Reset panel layout</button>
              </div>
            </Popover>
            <button
              className="icon"
              aria-label="Shortcuts and gestures"
              title="Shortcuts and gestures (?)"
              onClick={() => setHelp(!help)}
            >
              <CircleHelp size={16} />
            </button>
            <span className="divider" />
            {panelToggle("activity", PanelBottom, "annotation list")}
            {panelToggle("inspector", PanelRight, "inspector")}
          </div>
          {help && <StudioGuide onClose={() => setHelp(false)} />}
          <div className="timeline-stage">
            {(!clip.analysis_ready || !analysis) && (
              <div className="stage-status" role="status">
                <LoaderCircle size={14} className="spin" />
                {clip.analysis_ready ? "Loading pitch and spectrogram…" : jobMsg || "Analysing audio…"}
              </div>
            )}
            <Timeline
              ref={tl}
              duration={duration}
              analysis={analysis}
              spectrogram={spec}
              player={player}
              labels={labels}
              regions={anns}
              suggestions={sugg}
              lyrics={lyrics}
              editable
              initialTime={anns[0]?.start ?? 0}
              selection={selection}
              pickedRanges={pickedRanges}
              onPickLyric={pickLyric}
              inlineEdit={inlineEdit}
              onInlineEdit={openInline}
              onCutLyric={busy ? undefined : cut}
              onEraseRegion={(id) => {
                const region = anns.find((r) => r.id === id) ?? sugg.find((r) => r.id === id);
                if (region) removeRegion(region);
              }}
              onEraseLyric={busy ? undefined : (unit) => silence([unit])}
              inlineEditor={inlineEdit && <InlineLyricEditor
                key={`${inlineEdit.kind}/${inlineEdit.start}/${inlineEdit.end}`}
                edit={inlineEdit} tokens={lyrics} language={language} onApply={saveInline} onFeedback={setInlineFeedback}
                onClose={focusTrack => {
                  setInlineEdit(null);
                  if (inlineEdit.kind === "insert") setSelection(null);
                  if (focusTrack) tl.current?.focus();
                }} />}
              inPoint={inPoint}
              onSelection={(range) => {
                setSelection(range);
                if (range) { setSelectedId(null); setInPoint(null); }
              }}
              selectedId={selectedId}
              onCreate={(id, start, end) => { setSelection(null); addTechnique(id, [[start, end]]); }}
              onChange={changeRegion}
              onEditRegion={editRegion}
              onSelect={(id) => {
                setSelectedId(id);
                if (id) {
                  setInPoint(null);
                  const next = sugg.some(r => r.id === id) ? "suggestions" : "annotations";
                  if (next !== tab || !items.some(row => row.region.id === id)) setEventFilter("");
                  setTab(next);
                }
              }}
              onLyricsChange={lyricsChange}
              onCancelEdit={() => {
                const origin = dragOrigin.current;
                if (origin) {
                  setAnns(origin.anns);
                  setSugg(origin.sugg);
                  setLyrics(origin.lyrics);
                  dragOrigin.current = null;
                }
              }}
              reviewRange={meta.review_range}
              showSpec={view.spec}
              showPitch={view.pitch}
              showNotes={view.notes}
              contrast={view.contrast}
              hidden={shownHidden}
              specHeight={pitchHeight}
              tool={tool}
              activeLabel={passLabel?.id}
              trackMode={tracks}
              follow={follow}
              script={script}
            />
          </div>
          <Transport
            player={player}
            selection={chosenRange}
            onZoom={(f) => tl.current?.zoomBy(f)}
            onFit={() => tl.current?.fit()}
            onFitSelection={() => chosenRange && tl.current?.fitRange(...chosenRange)}
          />
        </main>
        <Pane panel="activity">
          <section className="list-pane" aria-label="Annotations, suggestions and lyrics">
            <div className="pane-tabs" role="tablist">
              {(
                [
                  ["annotations", "Annotations", anns.filter((r) => !shownHidden.has(r.label)).length],
                  ["suggestions", "Suggestions", sugg.filter((r) => !shownHidden.has(r.label)).length],
                  ["lyrics", "Lyrics", lyrics.filter((t) => t.reading).length],
                ] as const
              ).map(([key, title, n]) => (
                <button
                  key={key}
                  role="tab"
                  className={`${tab === key ? "current" : ""} ${key === "suggestions" && n ? "attention" : ""}`}
                  aria-selected={tab === key}
                  onClick={() => changeTab(key)}
                >
                  {title}
                  <small>{n}</small>
                </button>
              ))}
              <span className="grow" />
              <HidePanel panel="activity" />
            </div>
            {tab === "lyrics" ? (
              <div className="lyrics-tab">
                <section className="lyrics-source">
                  <div className="lyrics-source-head">
                    <h3>Source lyrics</h3>
                    <LanguageSelect value={language} onChange={setLanguage} disabled={busy} />
                  </div>
                  <textarea
                    aria-label="Source lyrics"
                    rows={5}
                    value={lyricsText}
                    disabled={busy}
                    lang={language}
                    onFocus={() => { sourceOnFocus.current = lyricsText; }}
                    onChange={(e) => setLyricsText(e.target.value)}
                    onBlur={() => {
                      if (lyricsText !== sourceOnFocus.current)
                        commit({ lyricsText }, { ...snap(), lyricsText: sourceOnFocus.current });
                    }}
                    placeholder="Paste the lyrics here, one sung phrase per line"
                  />
                  <div className="row">
                    <button className="primary" disabled={busy || !clip.analysis_ready || !lyricsText.trim()} onClick={runAlign}>
                      {task === "align" ? <LoaderCircle size={14} className="spin" /> : null}
                      {task === "align" ? "Aligning…" : lyrics.length ? "Re-align to audio" : "Align to audio"}
                    </button>
                    <button
                      className="ghost-button danger"
                      disabled={busy || !lyrics.length}
                      title="Remove all syllable timing from this clip (undo restores it)"
                      onClick={() => commit({ lyrics: [] })}
                    >
                      Remove timing
                    </button>
                  </div>
                  <label
                    className="switch-row"
                    title="Listen for sung syllables the text leaves out (あ, oh, 啊…) and add them in parentheses. It finds about a third of them, and occasionally adds one that is not there."
                  >
                    Find ad-libs
                    <input type="checkbox" checked={findAdlibs} disabled={busy} onChange={(e) => setFindAdlibs(e.target.checked)} />
                  </label>
                  {!clip.analysis_ready && <p className="hint">Alignment becomes available once the audio analysis finishes.</p>}
                </section>
                <section className="lyrics-words">
                  <h3>Timed words</h3>
                  <WordList tokens={lyrics} onEdit={editWord} busy={busy} />
                </section>
              </div>
            ) : (
              <div className="event-content">
                {(tab === "suggestions" || eventRows.length > 0 || eventFilter) && (
                  <div className="list-toolbar">
                    {(eventRows.length > 0 || eventFilter) && (
                      <label className="search">
                        <Search size={14} />
                        <input
                          type="search"
                          aria-label="Find events by technique or lyric"
                          placeholder="Find technique or lyric"
                          value={eventFilter}
                          onChange={(e) => setEventFilter(e.target.value)}
                        />
                      </label>
                    )}
                    {tab === "suggestions" && sugg.length > 0 && (
                      <select aria-label="Suggestion order" value={reviewOrder} onChange={(e) => setReviewOrder(e.target.value as ReviewOrder)}>
                        <option value="time">In time order</option>
                        <option value="low">Least confident first</option>
                        <option value="high">Most confident first</option>
                      </select>
                    )}
                    <span className="grow" />
                    {tab === "suggestions" && (
                      <>
                        <div className="detector" role="group" aria-label="Detector">
                          <select aria-label="Detector" value={suggestSource} onChange={(e) => setSuggestSource(e.target.value)}>
                            <option value="rules">Pitch rules</option>
                            {models.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.name}
                              </option>
                            ))}
                          </select>
                          <button disabled={busy || !clip.analysis_ready} onClick={runSuggest} title="Run the detector on this clip">
                            {task === "detect" ? <LoaderCircle size={14} className="spin" /> : <WandSparkles size={14} />}
                            {task === "detect" ? "Detecting…" : "Detect"}
                          </button>
                        </div>
                        {sugg.length > 0 && (
                          <>
                            <button disabled={!items.length} onClick={() => reviewShown(true)} title="Accept every suggestion in the list (Shift+A)">
                              <CheckCheck size={14} /> Accept {items.length}
                            </button>
                            <button className="ghost-button" disabled={!items.length} onClick={() => reviewShown(false)} title="Reject every suggestion in the list">
                              Reject {items.length}
                            </button>
                          </>
                        )}
                      </>
                    )}
                  </div>
                )}
                {items.length ? (
                  <EventList
                    rows={items}
                    selectedId={selectedId}
                    suggestions={tab === "suggestions"}
                    showLyrics={lyrics.length > 0}
                    onChoose={choose}
                    onEdit={editRegion}
                    onPlay={(r) => player.playRange(r.start, r.end)}
                    onAccept={(r) => accept([r.id])}
                    onRemove={removeRegion}
                  />
                ) : (
                  <div className="list-empty">
                    <ListMusic size={18} aria-hidden="true" />
                    {eventFilter ? (
                      <>
                        <p>Nothing matches “{eventFilter}”.</p>
                        <button onClick={() => setEventFilter("")}>Clear search</button>
                      </>
                    ) : eventRows.length > 0 ? (
                      <>
                        <p>
                          {solo
                            ? `No ${passLabel ? passName : "technique"} ${tab === "suggestions" ? "suggestions" : "annotations"} yet. Solo hides the other techniques.`
                            : `Every ${tab === "suggestions" ? "suggestion" : "annotation"} here belongs to a hidden technique.`}
                        </p>
                        <button onClick={showAll}>Show every technique</button>
                      </>
                    ) : tab === "suggestions" ? (
                      <>
                        <p>
                          No suggestions to review. Detection pre-labels this clip so you only accept, adjust or reject.
                        </p>
                        <button className="primary" disabled={busy || !clip.analysis_ready} onClick={runSuggest}>
                          {task === "detect" ? <LoaderCircle size={14} className="spin" /> : <WandSparkles size={14} />}
                          {task === "detect"
                            ? "Detecting…"
                            : `Detect with ${suggestSource === "rules" ? "pitch rules" : models.find((m) => m.id === suggestSource)?.name ?? "model"}`}
                        </button>
                      </>
                    ) : (
                      <p>
                        {passLabel ? (
                          <>No {passName} yet. Press <kbd>I</kbd> and <kbd>O</kbd> while listening, or select a range (or a lyric) and press <kbd>Enter</kbd>.</>
                        ) : (
                          <>No annotations yet. Pick a technique pass with <kbd>↓</kbd> to start marking.</>
                        )}
                      </p>
                    )}
                  </div>
                )}
                {items.length > 0 && (
                  <div className="list-footer">
                    {tab === "suggestions" && (
                      <>
                        <button
                          className="primary"
                          disabled={!selectedIsSugg || selectedIndex < 0 || selected!.end <= selected!.start}
                          title="Accept and move to the next suggestion (Enter)"
                          onClick={() => reviewSelected(true)}
                        >
                          <Check size={14} /> Accept <kbd>Enter</kbd>
                        </button>
                        <button
                          disabled={!selectedIsSugg || selectedIndex < 0}
                          title="Reject and move to the next suggestion (Delete)"
                          onClick={() => reviewSelected(false)}
                        >
                          <X size={14} /> Reject <kbd>Del</kbd>
                        </button>
                      </>
                    )}
                    <span className="grow" />
                    <button className="icon" title={passLabel ? "Previous (B)" : "Previous ([)"} aria-label="Previous event" disabled={selectedIndex === 0} onClick={() => stepEvent(-1)}>
                      <ChevronLeft size={15} />
                    </button>
                    <span className="list-position">
                      {selectedIndex >= 0 ? `${selectedIndex + 1} of ${items.length}` : `${items.length} shown`}
                    </span>
                    <button
                      className="icon"
                      title={passLabel ? "Next (N)" : "Next (])"}
                      aria-label="Next event"
                      disabled={selectedIndex === items.length - 1}
                      onClick={() => stepEvent(1)}
                    >
                      <ChevronRight size={15} />
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>
        </Pane>
        <Pane panel="inspector">
          <aside className="inspector" aria-label="Inspector">
            <div className="pane-header">
              <h2>Inspector</h2>
              <HidePanel panel="inspector" />
            </div>
            <div className="inspector-scroll">
              <section className="insp-section">
                {selected && current ? (
                  <>
                    <div className="sel-head" style={{ "--c": current.color } as React.CSSProperties}>
                      <span className="symbol-box" aria-hidden="true">{current.symbol}</span>
                      <div>
                        <strong>{current.name.split(" (")[0]}</strong>
                        <small>{[current.name_ja, current.category === "pitch" ? "Pitch ornament" : "Voice & timbre"].filter(Boolean).join(" · ")}</small>
                      </div>
                    </div>
                    <p className={`sel-kind ${selectedIsSugg ? "suggestion" : ""}`}>
                      {selectedIsSugg
                        ? `Suggestion${selected.confidence != null ? ` · ${Math.round(selected.confidence * 100)}% confident` : ""}`
                        : selected.source?.startsWith("accepted") ? "Annotation · accepted suggestion" : "Annotation"}
                    </p>
                    <label className="field">
                      Technique
                      <select value={selected.label} onChange={(e) => relabel(selected.id, e.target.value)}>
                        {labels.map((l) => (
                          <option value={l.id} key={l.id}>
                            {l.name}
                          </option>
                        ))}
                      </select>
                    </label>
                    {selected.start === selected.end && (
                      <p className="callout">
                        <TriangleAlert size={14} /> This annotation has a single time. Set a start or end to use it for training.
                      </p>
                    )}
                    <div className="field-grid">
                      {(["start", "end"] as const).map((k) => (
                        <label key={k} className="field">
                          {k === "start" ? "Start (s)" : "End (s)"}
                          <input
                            key={selected.id + selected[k]}
                            ref={k === "start" ? regionStart : undefined}
                            className="num"
                            type="number"
                            step=".001"
                            min={k === "start" ? 0 : r3(selected.start + 0.001)}
                            max={k === "start" ? r3(selected.end - 0.001) : duration}
                            defaultValue={selected[k]}
                            onBlur={(e) => {
                              const n = e.target.valueAsNumber;
                              if (n !== selected[k] && e.target.validity.valid)
                                changeRegion(
                                  selected.id,
                                  k === "start" ? n : selected.start,
                                  k === "end" ? n : selected.end,
                                  true,
                                );
                              e.target.value = String(selected[k]);
                            }}
                            onKeyDown={(e) => {
                              if (e.key === "Enter" && e.currentTarget.reportValidity()) e.currentTarget.blur();
                              if (e.key === "Escape") {
                                e.currentTarget.value = String(selected[k]);
                                e.currentTarget.blur();
                              }
                            }}
                          />
                        </label>
                      ))}
                    </div>
                    <div className="metric-row">
                      <span>Length</span>
                      <b className="num">{selected.start === selected.end ? "Needs range" : `${Math.round((selected.end - selected.start) * 1000)} ms`}</b>
                    </div>
                    <div className="action-row">
                      <button disabled={selected.end <= selected.start} onClick={() => player.playRange(selected.start, selected.end)} title="Play exactly this annotation (Space) · P adds 0.3 s either side">
                        <Headphones size={14} /> Play
                      </button>
                      {selectedIsSugg && (
                        <button className="primary" disabled={selected.end <= selected.start} onClick={() => reviewSelected(true)} title="Accept (Enter)">
                          <Check size={14} /> Accept
                        </button>
                      )}
                      <button className="ghost-button danger" onClick={deleteSelected} title={selectedIsSugg ? "Reject (Delete)" : "Delete (Delete)"}>
                        {selectedIsSugg ? <X size={14} /> : <Trash2 size={14} />} {selectedIsSugg ? "Reject" : "Delete"}
                      </button>
                    </div>
                  </>
                ) : picks.length > 0 || selection ? (
                  <>
                    <h3>{picks.length ? "Lyric selection" : "Time selection"}</h3>
                    {picks.length > 0 && (
                      <p className="sel-lyric" lang={language}>{sole ? pickText : `${picks.length} intervals`}</p>
                    )}
                    {selection && (
                      <div className="metric-row">
                        <span className="num">{timecode(selection[0], 3)} – {timecode(selection[1], 3)}</span>
                        <b className="num">
                          {picks.length > 1
                            ? `${Math.round(picks.reduce((sum, p) => sum + p.end - p.start, 0) * 1000)} ms`
                            : `${Math.round((selection[1] - selection[0]) * 1000)} ms`}
                        </b>
                      </div>
                    )}
                    <p className="hint">
                      {passLabel
                        ? <>Press <kbd>Enter</kbd> to mark it as {passName}. Other… in the toolbar adds a different technique.</>
                        : picks.length
                          ? <>{sole ? <><kbd>Enter</kbd> edits the {pickNoun}; </> : null}<kbd>Del</kbd> deletes it and leaves silence. Drag an edge on the timeline to retime it.</>
                          : <>Play or loop it to listen closely. Pick a technique pass to mark it.</>}
                    </p>
                    <div className="action-row">
                      {canAddPass && (
                        <button className="primary" onClick={addPass} title={`Add ${passName} (Enter)`}>
                          <Plus size={14} /> {passName}
                        </button>
                      )}
                      {selection && (
                        <button onClick={() => player.playRange(selection[0], selection[1])} title="Play exactly the selection (Space) · P adds 0.3 s either side">
                          <Headphones size={14} /> Play
                        </button>
                      )}
                      {selection && (
                        <button onClick={() => player.setLoop(player.loop ? null : selection)} aria-pressed={!!player.loop} title="Loop the selection (L)">
                          <Repeat2 size={14} /> {player.loop ? "Stop loop" : "Loop"}
                        </button>
                      )}
                      {selection && (
                        <button onClick={() => tl.current?.fitRange(...selection)} title="Zoom to the selection (Shift+Z)">
                          <ScanSearch size={14} /> Zoom
                        </button>
                      )}
                      {sole && (
                        <button onClick={() => editWord(sole.ti, "start", sole.mi)} title="Edit the word, reading and exact timing">
                          <Pencil size={14} /> Edit lyric
                        </button>
                      )}
                      {picks.length > 0 && (
                        <button className="ghost-button danger" disabled={busy} onClick={() => silence(picks)} title="Delete and leave silence in its place (Del)">
                          <Eraser size={14} /> {silenceLabel}
                        </button>
                      )}
                    </div>
                  </>
                ) : (
                  <>
                    <h3>Nothing selected</h3>
                    {active?.description && <p className="hint">{active.description}</p>}
                    {passLabel ? (
                      <ul className="quick-help">
                        <li><kbd>I</kbd> … <kbd>O</kbd> while playing marks {passName}</li>
                        <li>Or drag a range, click a lyric, then <kbd>Enter</kbd></li>
                        <li><kbd>N</kbd> <kbd>B</kbd> step through the {passName} marks</li>
                        <li><kbd>Ctrl</kbd>+<kbd>Enter</kbd> finishes the pass</li>
                      </ul>
                    ) : (
                      <ul className="quick-help">
                        <li><kbd>N</kbd> <kbd>B</kbd> step through the syllables and play each</li>
                        <li><kbd>Enter</kbd> fixes the selected syllable’s sound</li>
                        <li>Drag an edge to retime it · <kbd>3</kbd> splits</li>
                        <li><kbd>Del</kbd> deletes it, leaving silence</li>
                      </ul>
                    )}
                  </>
                )}
              </section>
              <section className="insp-section">
                <h3>Clip review</h3>
                <div className="segmented status-seg" role="group" aria-label="Clip status">
                  {(
                    [
                      ["new", "New"],
                      ["in_progress", "In progress"],
                      ["done", "Done"],
                    ] as const
                  ).map(([value, name]) => (
                    <button
                      key={value}
                      className={meta.status === value ? "chosen" : ""}
                      aria-pressed={meta.status === value}
                      onClick={() => setStatus(value)}
                    >
                      {name}
                    </button>
                  ))}
                </div>
                <p className="hint">
                  {meta.status === "done"
                    ? "Every technique counts as fully annotated for training."
                    : "Tick a technique once it is fully annotated. Unticked techniques are left out of training for this clip."}
                </p>
                <div className="review-list">
                  {labels.map((l) => (
                    <label className="check review-item" key={l.id} style={{ "--c": l.color } as React.CSSProperties}>
                      <input
                        type="checkbox"
                        checked={reviewedSet.has(l.id)}
                        disabled={meta.status === "done"}
                        onChange={(e) =>
                          setMeta({
                            ...meta,
                            reviewed: e.target.checked
                              ? [...meta.reviewed, l.id]
                              : meta.reviewed.filter((id) => id !== l.id),
                          })
                        }
                      />
                      <span className="review-symbol" aria-hidden="true">{l.symbol}</span>
                      <span className="review-name">{l.name.split(" (")[0]}</span>
                      {counts[l.id] ? <span className="tool-count">{counts[l.id]}</span> : null}
                    </label>
                  ))}
                </div>
                <div className="metric-row">
                  <span>Review range</span>
                  <b className="num">
                    {meta.review_range ? `${timecode(meta.review_range[0])} – ${timecode(meta.review_range[1])}` : "Whole clip"}
                  </b>
                </div>
                <div className="action-row">
                  <button
                    disabled={!selection || selection[0] === selection[1]}
                    onClick={() => setMeta({ ...meta, review_range: selection })}
                    title="Limit review to the selected time range"
                  >
                    Use selection
                  </button>
                  {meta.review_range && (
                    <button className="ghost-button" onClick={() => setMeta({ ...meta, review_range: null })}>
                      Whole clip
                    </button>
                  )}
                </div>
              </section>
              <details className="insp-section">
                <summary>Clip details</summary>
                {(["name", "singer", "song"] as const).map((k) => (
                  <label key={k} className="field">
                    {{ name: "Name", singer: "Singer", song: "Song" }[k]}
                    <input value={meta[k]} onChange={(e) => setMeta({ ...meta, [k]: e.target.value })} />
                  </label>
                ))}
                <p className="hint">Training holds out whole singers (or songs) so the scores reflect unseen material.</p>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={meta.test_set}
                    onChange={(e) => setMeta({ ...meta, test_set: e.target.checked })}
                  />
                  Test set
                </label>
                <p className="hint">
                  Never trained on or used for tuning. Only the final scores use it, so keep the same clips marked to compare
                  models as you add annotations. Mark every clip of a singer to measure unseen voices.
                </p>
                <button
                  className="ghost-button danger"
                  onClick={async () => {
                    if (confirm("Delete this clip and its annotations? This can’t be undone.")) {
                      await saveNow();
                      savedPayload.current = null;
                      await api.deleteClip(pid, cid);
                      nav(`/annotate/${pid}`);
                    }
                  }}
                >
                  <Trash2 size={14} /> Delete clip
                </button>
              </details>
            </div>
          </aside>
        </Pane>
      </StudioWorkspace>
      <footer className={`statusbar ${selection ? "has-range" : ""} ${saveState === "error" ? "is-error" : ""}`}>
        <span role="status" id="lyric-edit-status" className="status-text">{statusText}</span>
        <span className="grow" />
        {chosenRange && (
          <span className="selection-readout num">
            {timecode(chosenRange[0], 3)} – {timecode(chosenRange[1], 3)}
            <b>
              {picks.length > 1
                ? `${Math.round(picks.reduce((sum, p) => sum + p.end - p.start, 0) * 1000)} ms selected`
                : `${Math.round((chosenRange[1] - chosenRange[0]) * 1000)} ms`}
            </b>
          </span>
        )}
        <span className="annotation-total">
          {anns.length} annotation{anns.length === 1 ? "" : "s"}
          {sugg.length > 0 && ` · ${sugg.length} to review`}
        </span>
      </footer>
      {wordEdit && lyrics[wordEdit.index] && <WordEditor key={wordEdit.index} tokens={lyrics} index={wordEdit.index}
        field={wordEdit.field} initialUnit={wordEdit.unit} source={lyricsText} duration={duration} canHear={player.ready}
        onHear={player.playRange} onClose={() => setWordEdit(null)}
        onApply={(tokens, text, next) => {
          if (tokens !== lyrics) commit(text == null ? { lyrics: tokens } : { lyrics: tokens, lyricsText: text });
          if (next == null) setWordEdit(null);
          else editWord(next, wordEdit.field, null, tokens);
        }} />}
      {library && (
        <LabelEditor
          labels={labels}
          create={library === "new"}
          onClose={() => setLibrary(null)}
          onSave={async (next) => {
            const p = await api.updateProject(pid, { labels: next });
            setProject({ ...project, labels: p.labels });
            if (!next.some((l) => l.id === activeLabel)) setActiveLabel(next[0].id);
          }}
        />
      )}
    </div>
  );
}
