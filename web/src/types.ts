export type Category = "pitch" | "timbre";
export type LyricLanguage = "ja" | "en" | "zh";
/** Placement of a technique's symbol on the lyric sheet (see utatte/labels.py). */
export type Anchor = "start" | "end" | "between" | "span";

export interface LabelDef {
  id: string;
  name: string;
  name_ja?: string;
  symbol: string;
  color: string;
  category: Category;
  anchor: Anchor;
  key?: string;
  min_duration?: number;
  merge_gap?: number;
  description?: string;
}

export interface Region {
  id: string;
  label: string;
  start: number;
  end: number;
  source?: string;
  confidence?: number | null;
}

export interface Mora {
  kana: string;
  romaji: string;
  start: number | null;
  end: number | null;
}

export interface LyricToken {
  language?: LyricLanguage;
  corrected?: boolean;
  /** Sung but missing from the source text (an ad-lib the aligner found). */
  inserted?: boolean;
  /** Reading chosen by listening to the recording instead of the dictionary one. */
  heard?: boolean;
  surface: string;
  reading: string;
  line: number;
  morae: Mora[];
  start?: number | null;
  end?: number | null;
}

export interface Note {
  start: number;
  end: number;
  core_start: number;
  core_end: number;
  pitch: number;
}

export interface AnalysisData {
  duration: number;
  n_frames: number;
  frame_rate: number;
  midi: (number | null)[];
  conf: number[];
  notes: Note[];
  segments: [number, number][];
  rule_events: { label: string; start: number; end: number; confidence: number }[];
  vib_rate: number[];
  vib_extent: number[];
  spec: { midi_lo: number; midi_hi: number; bins_per_semitone: number };
  pitch_backend: string;
}

export interface Spectrogram {
  bins: number;
  frames: number;
  data: Uint8Array;
}

export interface Job {
  id: string;
  kind: string;
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  message: string;
  error: string | null;
  result: any;
}

export interface Project {
  id: string;
  name: string;
  labels: LabelDef[];
  created: number;
  n_clips?: number;
  resume_clip?: string;
  n_done?: number;
  annotated_seconds?: number;
  clips?: ClipSummary[];
}

export type ClipStatus = "new" | "in_progress" | "done";

export interface ClipSummary {
  id: string;
  name: string;
  singer: string;
  song: string;
  duration: number | null;
  status: ClipStatus;
  reviewed: string[];
  n_annotations: number;
  has_lyrics: boolean;
  test_set?: boolean;
}

export interface Clip extends ClipSummary {
  language: LyricLanguage;
  project: string;
  annotations: Region[];
  suggestions: Region[];
  lyrics_text: string;
  lyrics: LyricToken[];
  review_range: [number, number] | null;
  notes: string;
  analysis_ready: boolean;
  analysis_job?: Job;
}

export interface ViewerEvent extends Omit<Region, "id"> {
  source: string;
  morae: [number, number][];
  anchor_mora: [number, number] | null;
}

export interface DetectedEvent extends ViewerEvent {
  confidence: number;
  source: "model" | "rules";
}

export interface SessionResult {
  language?: LyricLanguage;
  events: DetectedEvent[];
  labels: LabelDef[];
  model: { id: string; name: string; labels: string[]; thresholds: Record<string, number> } | null;
  probs: { labels: string[]; frames: number; b64: string } | null;
  lyrics: LyricToken[];
  lyrics_text: string;
  duration: number;
  offsets?: Record<string, number>;
}

export interface Session {
  language: LyricLanguage;
  id: string;
  name: string;
  audio: string;
  lyrics_text: string;
  created: number;
  status: "pending" | "running" | "done" | "failed" | "interrupted";
  result: SessionResult | null;
  error: string | null;
  job?: string;
  job_info?: Job;
}

export interface ClassMetrics {
  threshold: number;
  n_pos_frames: number;
  segment: { precision: number; recall: number; f1: number };
  event?: { precision: number; recall: number; f1: number };
  ap?: number | null;
  segment_ci?: [number, number] | null;
  split?: number | null;
}

export interface EvalReport {
  split?: "tune" | "test";
  per_class: Record<string, ClassMetrics>;
  segment: { macro_f1: number; micro: { f1: number } };
  event?: { macro_f1: number; micro: { f1: number } };
  mean_ap?: number | null;
  n_clips?: number;
  seconds?: number;
  groups?: string[];
  ci?: { level: number; n_units: number; unit: string; macro_f1: [number, number] | null } | null;
}

export interface ModelMeta {
  id: string;
  name: string;
  created: number;
  status: string;
  ready?: boolean;
  error?: string;
  progress?: string;
  epoch?: number;
  epochs?: number;
  label_ids?: string[];
  projects?: string[];
  data?: Record<string, any>;
  best?: { score: number | null; epoch: number };
  metrics?: EvalReport | null;
  tune_metrics?: EvalReport | null;
  split_thresholds?: Record<string, number>;
  train_config?: Record<string, any>;
  log_tail?: string;
  history?: { epoch: number; loss: number; val_macro_f1?: number; val_per_class?: Record<string, number> }[];
}
