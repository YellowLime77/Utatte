import type { AnalysisData, Clip, Job, LabelDef, LyricLanguage, LyricToken, ModelMeta, Project, Session, SessionResult, Spectrogram } from "./types";

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) {
    init.body = body;
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not json */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => req<{ ok: boolean; version: string; device: string }>("GET", "/api/health"),
  parseLyrics: (text: string, language: LyricLanguage) => req<LyricToken[]>("POST", "/api/lyrics/parse", {text, language}),
  correctReading: (token: LyricToken, reading: string) => req<LyricToken>("POST", "/api/lyrics/reading", {token, reading}),
  correctSessionReading: (sid: string, index: number, token: LyricToken, reading: string) =>
    req<SessionResult>("PUT", `/api/sessions/${sid}/reading`, {index, surface: token.surface, previous_reading: token.reading, reading}),
  defaultLabels: () => req<LabelDef[]>("GET", "/api/labels/default"),
  settings: () => req<{ default_model?: string | null }>("GET", "/api/settings"),
  setSettings: (s: { default_model: string | null }) => req("PUT", "/api/settings", s),
  job: (id: string) => req<Job>("GET", `/api/jobs/${id}`),

  projects: () => req<Project[]>("GET", "/api/projects"),
  createProject: (name: string) => req<Project>("POST", "/api/projects", { name }),
  project: (pid: string) => req<Project>("GET", `/api/projects/${pid}`),
  updateProject: (pid: string, body: Partial<Pick<Project, "name" | "labels">>) => req<Project>("PUT", `/api/projects/${pid}`, body),
  deleteProject: (pid: string) => req("DELETE", `/api/projects/${pid}`),
  importGTSinger: (root: string, include_extra: boolean) => req<Job>("POST", "/api/projects/import-gtsinger", { root, include_extra }),

  uploadClips: (pid: string, files: File[], singer: string, song: string) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("singer", singer);
    fd.append("song", song);
    return req<Clip[]>("POST", `/api/projects/${pid}/clips`, fd);
  },
  clip: (pid: string, cid: string) => req<Clip>("GET", `/api/projects/${pid}/clips/${cid}`),
  updateClip: (pid: string, cid: string, body: Record<string, unknown>) => req<Clip>("PUT", `/api/projects/${pid}/clips/${cid}`, body),
  deleteClip: (pid: string, cid: string) => req("DELETE", `/api/projects/${pid}/clips/${cid}`),
  clipAudioUrl: (pid: string, cid: string) => `/api/projects/${pid}/clips/${cid}/audio`,
  clipAnalysis: (pid: string, cid: string) => req<AnalysisData>("GET", `/api/projects/${pid}/clips/${cid}/analysis`),
  clipSpectrogram: (pid: string, cid: string) => fetchSpectrogram(`/api/projects/${pid}/clips/${cid}/spectrogram`),
  alignClip: (pid: string, cid: string, lyrics_text: string, language: LyricLanguage, adlibs = true) =>
    req<Job>("POST", `/api/projects/${pid}/clips/${cid}/align`, { lyrics_text, language, adlibs }),
  suggest: (pid: string, cid: string, model_id: string | null) => req<Job>("POST", `/api/projects/${pid}/clips/${cid}/suggest`, { model_id }),

  models: () => req<ModelMeta[]>("GET", "/api/models"),
  model: (mid: string) => req<ModelMeta>("GET", `/api/models/${mid}`),
  train: (body: Record<string, unknown>) => req<{ id: string }>("POST", "/api/models/train", body),
  stopTraining: (mid: string) => req("POST", `/api/models/${mid}/stop`),
  renameModel: (mid: string, name: string) => req("PUT", `/api/models/${mid}`, { name }),
  deleteModel: (mid: string) => req("DELETE", `/api/models/${mid}`),

  sessions: () => req<Session[]>("GET", "/api/sessions"),
  createSession: (file: File, lyrics_text: string, model_id: string, language: LyricLanguage) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("lyrics_text", lyrics_text);
    fd.append("language", language);
    fd.append("model_id", model_id);
    return req<Session>("POST", "/api/sessions", fd);
  },
  session: (sid: string) => req<Session>("GET", `/api/sessions/${sid}`),
  sessionAudioUrl: (sid: string) => `/api/sessions/${sid}/audio`,
  sessionAnalysis: (sid: string) => req<AnalysisData>("GET", `/api/sessions/${sid}/analysis`),
  sessionSpectrogram: (sid: string) => fetchSpectrogram(`/api/sessions/${sid}/spectrogram`),
  rerunSession: (sid: string, body: { lyrics_text?: string; model_id?: string; language?: LyricLanguage }) => req<{ job: string }>("POST", `/api/sessions/${sid}/rerun`, body),
  redecode: (sid: string, global_offset: number, offsets: Record<string, number>) =>
    req<SessionResult>("POST", `/api/sessions/${sid}/redecode`, { global_offset, offsets }),
  sessionToProject: (sid: string, project_id: string) => req<{ project: string; clip: string }>("POST", `/api/sessions/${sid}/to-project`, { project_id }),
  deleteSession: (sid: string) => req("DELETE", `/api/sessions/${sid}`),
};

async function fetchSpectrogram(url: string): Promise<Spectrogram> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status}: spectrogram`);
  const bins = Number(res.headers.get("X-Bins"));
  const frames = Number(res.headers.get("X-Frames"));
  const data = new Uint8Array(await res.arrayBuffer());
  return { bins, frames, data };
}

export async function waitForJob(id: string, onProgress?: (j: Job) => void, intervalMs = 700): Promise<Job> {
  for (;;) {
    const j = await api.job(id);
    onProgress?.(j);
    if (j.status === "done") return j;
    if (j.status === "failed") throw new Error(j.error || "job failed");
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}

export function decodeProbs(b64: string, nLabels: number, frames: number): Float32Array[] {
  const bin = atob(b64);
  const out: Float32Array[] = [];
  for (let c = 0; c < nLabels; c++) {
    const arr = new Float32Array(frames);
    const off = c * frames;
    for (let t = 0; t < frames; t++) arr[t] = bin.charCodeAt(off + t) / 255;
    out.push(arr);
  }
  return out;
}
