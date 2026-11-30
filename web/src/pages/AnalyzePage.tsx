import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  ChevronRight,
  Download,
  Ellipsis,
  FileAudio,
  FolderOpen,
  LoaderCircle,
  RefreshCw,
  SquarePen,
  Trash2,
  TriangleAlert,
  Upload,
} from "lucide-react";
import { api } from "../api";
import { usePlayer } from "../audio";
import { LanguageSelect } from "../components/LyricLanguage";
import { Popover } from "../components/Popover";
import { RecordingViewer } from "../components/RecordingViewer";
import { fmtDuration, titleCase, usePoll } from "../hooks";
import { clipTitle } from "../notation";
import type { AnalysisData, LyricLanguage, ModelMeta, Project, Session, Spectrogram } from "../types";

const AUDIO = /audio|\.(wav|flac|mp3|m4a|ogg|aac|opus)$/i;

function DetectorSelect({ models, value, onChange }: { models: ModelMeta[]; value: string; onChange: (id: string) => void }) {
  const ready = models.filter((m) => m.ready && m.status === "ready");
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {ready.map((m) => (
        <option key={m.id} value={m.id}>
          {m.name}
          {m.metrics ? ` · F1 ${(m.metrics.segment.macro_f1 * 100).toFixed(0)}%` : ""}
        </option>
      ))}
      <option value="rules">Pitch rules only (no trained model)</option>
    </select>
  );
}

function NewAnalysis({
  models,
  defaultModel,
  onCreated,
}: {
  models: ModelMeta[];
  defaultModel: string | null;
  onCreated: (s: Session) => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [over, setOver] = useState(false);
  const [lyrics, setLyrics] = useState("");
  const [language, setLanguage] = useState<LyricLanguage>("ja");
  const [model, setModel] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ready = models.filter((m) => m.ready && m.status === "ready");
  const chosen =
    model ?? (defaultModel && ready.some((m) => m.id === defaultModel) ? defaultModel : (ready[0]?.id ?? "rules"));
  const submit = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      onCreated(await api.createSession(file, lyrics, chosen, language));
      setFile(null);
      setLyrics("");
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <form
      className="card new-analysis"
      onSubmit={(e) => {
        e.preventDefault();
        void submit();
      }}
    >
      <div className="card-head">
        <h2>New analysis</h2>
      </div>
      <div className="card-body">
        <label
          className={`file-drop ${over ? "over" : ""} ${file ? "has-file" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            const dropped = [...e.dataTransfer.files].find((f) => AUDIO.test(f.type + f.name));
            if (dropped) setFile(dropped);
          }}
        >
          <input
            type="file"
            accept="audio/*,.wav,.flac,.mp3,.m4a,.ogg"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          {file ? <FileAudio size={22} /> : <Upload size={22} />}
          <strong>{file ? file.name : "Drop a vocal track here, or click to choose"}</strong>
          <span>{file ? `${(file.size / 1048576).toFixed(1)} MB · click to choose another` : "WAV, FLAC, MP3, M4A or OGG · isolated vocals work best"}</span>
        </label>
        <div className="form-row">
          <LanguageSelect value={language} onChange={setLanguage} />
          <label className="field grow">
            Detector
            <DetectorSelect models={models} value={chosen} onChange={setModel} />
          </label>
        </div>
        <label className="field">
          <span className="field-row">
            Lyrics <span className="optional">Optional · one sung phrase per line</span>
          </span>
          <textarea
            value={lyrics}
            onChange={(e) => setLyrics(e.target.value)}
            rows={7}
            lang={language}
            placeholder="Paste the lyrics to see techniques marked on each syllable"
          />
        </label>
        {!ready.length && (
          <p className="hint">
            No trained model yet, so only pitch ornaments are detected. <Link to="/models">Train a model</Link> to detect
            voice qualities too.
          </p>
        )}
        {error && <p className="callout error" role="alert"><TriangleAlert size={14} />{error}</p>}
        <div className="row">
          <button className="primary big" disabled={!file || busy}>
            {busy ? <LoaderCircle size={15} className="spin" /> : null}
            {busy ? "Uploading…" : "Analyze recording"}
          </button>
          <span className="hint">The first run downloads the pitch, alignment and encoder models.</span>
        </div>
      </div>
    </form>
  );
}

function StudioRecordings({ projects }: { projects: Project[] }) {
  const nav = useNavigate();
  const [pid, setPid] = useState("");
  const [project, setProject] = useState<Project | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!pid) return;
    let active = true;
    api.project(pid)
      .then((p) => active && setProject(p))
      .catch((e) => active && setError(String(e)));
    return () => {
      active = false;
    };
  }, [pid]);

  return (
    <section className="card">
      <div className="card-head">
        <h2>Studio clips</h2>
      </div>
      <div className="card-body">
        <p className="hint">View an annotated Studio clip on the lyric sheet.</p>
        <select
          aria-label="Studio project"
          value={pid}
          onChange={(e) => {
            setProject(null);
            setError("");
            setPid(e.target.value);
          }}
        >
          <option value="">Choose a project…</option>
          {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
        {pid && !error && (
          <select
            aria-label="Studio clip"
            value=""
            disabled={!project?.clips?.length}
            onChange={(e) => nav(`/analyze/project/${pid}/${e.target.value}`)}
          >
            <option value="" disabled>
              {!project ? "Loading clips…" : project.clips?.length ? "Open a clip…" : "No clips in this project"}
            </option>
            {project?.clips?.map((c) => <option key={c.id} value={c.id}>{clipTitle(c.name)}</option>)}
          </select>
        )}
        {error && <div className="error" role="alert">{error}</div>}
      </div>
    </section>
  );
}

function RecentList({ sessions, current }: { sessions: Session[]; current?: string }) {
  if (!sessions.length)
    return <p className="hint">Nothing analysed yet. Your analyses appear here.</p>;
  return (
    <ul className="recent-list">
      {[...sessions].sort((a, b) => b.created - a.created).map((s) => (
        <li key={s.id} className={s.id === current ? "current" : ""}>
          <Link to={`/analyze/${s.id}`}>
            <span className="recent-name">{s.name}</span>
            <span className="recent-meta">
              {s.result
                ? `${fmtDuration(s.result.duration)} · ${s.result.events.length} techniques`
                : new Date(s.created * 1000).toLocaleDateString()}
            </span>
            {s.status !== "done" && <span className={`badge ${s.status}`}>{titleCase(s.status)}</span>}
          </Link>
        </li>
      ))}
    </ul>
  );
}

export function AnalyzePage() {
  const { sid } = useParams();
  const nav = useNavigate();
  const [sessions, setSessions] = useState<Session[] | null>(null);
  const [models, setModels] = useState<ModelMeta[]>([]);
  const [defaultModel, setDefaultModel] = useState<string | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisData | null>(null);
  const [spec, setSpec] = useState<Spectrogram | null>(null);
  const [sensitivity, setSensitivity] = useState(0);
  const [projects, setProjects] = useState<Project[]>([]);
  const [sendTo, setSendTo] = useState("");
  const [editLyrics, setEditLyrics] = useState<string | null>(null);
  const [editLanguage, setEditLanguage] = useState<LyricLanguage | null>(null);
  const [rerunModel, setRerunModel] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [working, setWorking] = useState(false);
  const player = usePlayer(session && session.status === "done" ? api.sessionAudioUrl(session.id) : null);

  const refreshList = useCallback(async () => {
    setSessions(await api.sessions());
  }, []);
  useEffect(() => {
    refreshList().catch((e) => setMsg(String(e)));
    api.models().then(setModels).catch(() => {});
    api.settings().then((s) => setDefaultModel(s.default_model ?? null)).catch(() => {});
    api.projects().then(setProjects).catch(() => {});
  }, [refreshList]);

  useEffect(() => {
    setSession(null);
    setEditLyrics(null);
    setEditLanguage(null);
    setAnalysis(null);
    setSpec(null);
    setSensitivity(0);
    if (sid)
      api
        .session(sid)
        .then(setSession)
        .catch((e) => setMsg(String(e)));
  }, [sid]);

  const pending = !!session && (session.status === "pending" || session.status === "running");
  usePoll(
    async () => {
      if (!sid) return;
      const s = await api.session(sid);
      setSession(s);
      if (s.status !== "pending" && s.status !== "running") refreshList();
    },
    800,
    pending,
  );

  useEffect(() => {
    if (session?.status === "done" && !analysis) {
      api.sessionAnalysis(session.id).then(setAnalysis).catch((e) => setMsg(String(e)));
      api.sessionSpectrogram(session.id).then(setSpec).catch(() => {});
    }
  }, [session, analysis]);

  const result = session?.result ?? null;
  // sensitivity -> server-side re-decoding of stored probabilities
  const changedSensitivity = useRef(false);
  useEffect(() => {
    if (!session || session.status !== "done") return;
    if (!changedSensitivity.current) return;
    let live = true;
    const h = setTimeout(async () => {
      try {
        const res = await api.redecode(session.id, -sensitivity, {});
        if (live) setSession((s) => (s ? { ...s, result: res } : s));
      } catch (e) {
        if (live) setMsg(String(e));
      }
    }, 250);
    return () => {
      live = false;
      clearTimeout(h);
    };
  }, [sensitivity]); // eslint-disable-line react-hooks/exhaustive-deps

  const sendToProject = async () => {
    if (!session || !sendTo) return;
    setWorking(true);
    try {
      const r = await api.sessionToProject(session.id, sendTo);
      nav(`/annotate/${r.project}/${r.clip}`);
    } catch (e) {
      setMsg(String(e));
      setWorking(false);
    }
  };

  const rerun = async (model_id?: string) => {
    if (!session) return;
    setWorking(true);
    try {
      await api.rerunSession(session.id, { lyrics_text: editLyrics ?? undefined, language: editLanguage ?? undefined, model_id });
      setEditLyrics(null);
      setEditLanguage(null);
      setRerunModel(null);
      setAnalysis(null);
      setSpec(null);
      setSession(await api.session(session.id));
    } catch (e) {
      setMsg(String(e));
    } finally {
      setWorking(false);
    }
  };

  // ------------------------------------------------------------ home
  if (!sid)
    return (
      <div className="page analyzer-home">
        <div className="page-head">
          <div>
            <h1>Analyzer</h1>
            <p>
              Analyze a vocal track to see its singing techniques marked on the lyrics, with karaoke highlighting synced to
              playback.
            </p>
          </div>
        </div>
        {msg && <p className="callout error" role="alert"><TriangleAlert size={14} />{msg}</p>}
        <div className="home-grid">
          <NewAnalysis
            models={models}
            defaultModel={defaultModel}
            onCreated={(s) => {
              refreshList();
              nav(`/analyze/${s.id}`);
            }}
          />
          <div className="home-side">
            <section className="card">
              <div className="card-head">
                <h2>Recent analyses</h2>
              </div>
              <div className="card-body">
                {sessions === null ? <p className="hint">Loading…</p> : <RecentList sessions={sessions} />}
              </div>
            </section>
            {projects.length > 0 && <StudioRecordings projects={projects} />}
          </div>
        </div>
      </div>
    );

  // ------------------------------------------------------------ one recording
  const detectorName = result?.model ? result.model.name : "Pitch rules";
  const readyModels = models.filter((m) => m.ready && m.status === "ready");
  return (
    <div className="viewer-page">
      <header className="viewer-header">
        <nav className="crumbs" aria-label="Breadcrumb">
          <Link to="/analyze">Analyzer</Link>
          <ChevronRight size={13} aria-hidden="true" />
        </nav>
        <div className="viewer-heading">
          <h1 title={session?.name}>{session?.name ?? "Loading…"}</h1>
          {result && (
            <p>
              {detectorName} · {fmtDuration(result.duration)} · {result.events.length} technique
              {result.events.length === 1 ? "" : "s"}
              {sensitivity !== 0 && " · custom sensitivity"}
            </p>
          )}
        </div>
        <span className="grow" />
        {session && session.status === "done" && result && (
          <div className="header-actions">
            <Popover label="Re-run" icon={<RefreshCw size={14} />} buttonClass="ghost-button" title="Change lyrics, language or detector and analyze again">
              {(close) => (
                <form
                  className="popover-form rerun-form"
                  onSubmit={(e) => {
                    e.preventDefault();
                    close();
                    void rerun(rerunModel ?? undefined);
                  }}
                >
                  <h3>Re-run this analysis</h3>
                  <LanguageSelect value={editLanguage ?? session.language} onChange={setEditLanguage} />
                  <label className="field">
                    Detector
                    <DetectorSelect
                      models={models}
                      value={rerunModel ?? result.model?.id ?? (readyModels.length ? readyModels[0].id : "rules")}
                      onChange={setRerunModel}
                    />
                  </label>
                  <label className="field">
                    Lyrics
                    <textarea
                      rows={8}
                      lang={editLanguage ?? session.language}
                      value={editLyrics ?? session.lyrics_text}
                      onChange={(e) => setEditLyrics(e.target.value)}
                      placeholder="One sung phrase per line"
                    />
                  </label>
                  <div className="row">
                    <button
                      className="primary"
                      disabled={working || (editLyrics === null && editLanguage === null && rerunModel === null)}
                    >
                      <RefreshCw size={14} /> Re-align and analyze
                    </button>
                    <span className="hint">Replaces this result.</span>
                  </div>
                </form>
              )}
            </Popover>
            <Popover label="Export" icon={<Download size={14} />} buttonClass="ghost-button">
              <div className="menu-list">
                <a href={`/api/sessions/${session.id}/export?fmt=txt`} download>
                  <Download size={14} /> Lyric sheet <small>.txt</small>
                </a>
                <a href={`/api/sessions/${session.id}/export?fmt=json`} download>
                  <Download size={14} /> Events and lyrics <small>.json</small>
                </a>
              </div>
            </Popover>
            <Popover
              label="Correct in Studio"
              icon={<SquarePen size={14} />}
              buttonClass="primary"
              title="Copy this recording and its detections into a Studio project to fix them"
            >
              <div className="popover-form">
                <h3>Copy into a Studio project</h3>
                <p className="hint">The detections become suggestions you can accept, adjust or reject.</p>
                {projects.length ? (
                  <select aria-label="Project" value={sendTo} onChange={(e) => setSendTo(e.target.value)} data-autofocus>
                    <option value="">Choose a project…</option>
                    {projects.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                ) : (
                  <p className="hint">
                    <Link to="/annotate">Create a project</Link> first.
                  </p>
                )}
                <button className="primary" disabled={!sendTo || working} onClick={sendToProject}>
                  <FolderOpen size={14} /> Copy and open in Studio
                </button>
              </div>
            </Popover>
            <Popover icon={<Ellipsis size={16} />} caret={false} buttonClass="icon" title="More actions">
              <div className="menu-list">
                <button
                  className="danger"
                  onClick={async () => {
                    if (!confirm(`Delete the analysis “${session.name}”? This can’t be undone.`)) return;
                    await api.deleteSession(session.id);
                    refreshList();
                    nav("/analyze");
                  }}
                >
                  <Trash2 size={14} /> Delete analysis
                </button>
              </div>
            </Popover>
          </div>
        )}
      </header>
      {msg && (
        <p className="callout error viewer-alert" role="alert">
          <TriangleAlert size={14} />
          {msg}
          <button className="link-button" onClick={() => setMsg(null)}>Dismiss</button>
        </p>
      )}
      {!session && !msg && (
        <div className="page-state">
          <LoaderCircle size={20} className="spin" />
          <p>Opening analysis…</p>
        </div>
      )}
      {session && pending && (
        <div className="page-state">
          <LoaderCircle size={22} className="spin" />
          <h1>Analyzing {session.name}</h1>
          <div className="progress wide">
            <div style={{ width: `${(session.job_info?.progress ?? 0) * 100}%` }} />
          </div>
          <p>{session.job_info?.message || "Waiting in the queue…"}</p>
          <p className="hint">The first run downloads the pitch, alignment and encoder models.</p>
        </div>
      )}
      {session && (session.status === "failed" || session.status === "interrupted") && (
        <div className="page-state">
          <TriangleAlert size={22} />
          <h1>{session.status === "failed" ? "The analysis failed" : "The analysis was interrupted"}</h1>
          {session.error && <p className="error">{session.error}</p>}
          <div className="row">
            <button className="primary" disabled={working} onClick={() => rerun()}>
              <RefreshCw size={14} /> Try again
            </button>
            <Link className="button" to="/analyze">Back to the Analyzer</Link>
          </div>
        </div>
      )}
      {session && session.status === "done" && result && (
        <RecordingViewer
          result={result}
          duration={result.duration}
          player={player}
          analysis={analysis}
          spec={spec}
          sensitivity={{
            value: sensitivity,
            onChange: (value) => {
              changedSensitivity.current = true;
              setSensitivity(value);
            },
          }}
          onCorrectReading={async (i, value) => {
            const updated = await api.correctSessionReading(session.id, i, result.lyrics[i], value);
            setSession((s) => (s ? { ...s, result: updated } : s));
          }}
        />
      )}
    </div>
  );
}
