import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  ArrowRight,
  ArrowUpRight,
  Blocks,
  Check,
  ChevronLeft,
  ChevronRight,
  Ellipsis,
  FolderOpen,
  FolderPlus,
  LoaderCircle,
  Plus,
  Search,
  Settings2,
  Trash2,
  TriangleAlert,
  Upload,
} from "lucide-react";
import { clipContext, clipTitle } from "../notation";
import { api, waitForJob } from "../api";
import { LabelEditor } from "../components/LabelEditor";
import { Popover } from "../components/Popover";
import { fmtDuration } from "../hooks";
import type { ClipStatus, Project } from "../types";

const AUDIO = /audio|\.(wav|flac|mp3|m4a|ogg|aac|opus)$/i;
const PAGE = 60;

function Progress({ done, total }: { done: number; total: number }) {
  const pct = total ? Math.round((done / total) * 100) : 0;
  return (
    <div className="mini-progress" title={`${done} of ${total} clips done`}>
      <div className="progress">
        <div style={{ width: `${pct}%` }} />
      </div>
      <span className="num">{pct}%</span>
    </div>
  );
}

export function ProjectsPage() {
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [name, setName] = useState("");
  const [gtsRoot, setGtsRoot] = useState("");
  const [importMsg, setImportMsg] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [error, setError] = useState("");
  const nav = useNavigate();
  useEffect(() => {
    api.projects().then(setProjects).catch((e) => setError(String(e)));
  }, []);

  const create = async () => {
    try {
      const p = await api.createProject(name.trim() || "My annotations");
      nav(`/annotate/${p.id}`);
    } catch (e) {
      setError(String(e));
    }
  };
  const importGts = async () => {
    setImporting(true);
    try {
      setImportMsg("Starting…");
      const job = await api.importGTSinger(gtsRoot, false);
      const done = await waitForJob(job.id, (j) => setImportMsg(j.message || j.status), 1500);
      setImportMsg("Imported.");
      nav(`/annotate/${done.result.project}`);
    } catch (e) {
      setImportMsg(String(e));
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="page projects-page">
      <div className="page-head">
        <div>
          <h1>Studio</h1>
          <p>Projects hold clips and their own technique library. Annotate clips, then train a detector on them.</p>
        </div>
        <form
          className="actions new-project"
          onSubmit={(e) => {
            e.preventDefault();
            void create();
          }}
        >
          <input aria-label="New project name" placeholder="New project name" value={name} onChange={(e) => setName(e.target.value)} />
          <button className="primary">
            <FolderPlus size={15} /> Create project
          </button>
        </form>
      </div>
      {error && <p className="callout error" role="alert"><TriangleAlert size={14} />{error}</p>}
      {projects === null && !error ? (
        <div className="empty-state">
          <LoaderCircle size={20} className="spin" />
        </div>
      ) : projects && projects.length ? (
        <ul className="project-list">
          {projects.map((p) => (
            <li key={p.id} className="card project-row">
              <Link to={`/annotate/${p.id}`} className="project-main">
                <span className="project-icon"><FolderOpen size={18} /></span>
                <span className="project-text">
                  <strong>{p.name}</strong>
                  <span>
                    {p.n_clips ?? 0} clip{p.n_clips === 1 ? "" : "s"} · {p.n_done ?? 0} done · {fmtDuration(p.annotated_seconds)} fully
                    annotated · {p.labels.length} techniques
                  </span>
                </span>
              </Link>
              <Progress done={p.n_done ?? 0} total={p.n_clips ?? 0} />
              {p.resume_clip ? (
                <Link className="button" to={`/annotate/${p.id}/${p.resume_clip}`}>
                  Continue <ArrowRight size={14} />
                </Link>
              ) : (
                <Link className="button" to={`/annotate/${p.id}`}>
                  Open <ArrowRight size={14} />
                </Link>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <div className="card empty-state">
          <FolderOpen size={22} />
          <h3>No projects yet</h3>
          <p>Name a project above and create it, then add recordings to start annotating.</p>
        </div>
      )}
      <details className="card import-card">
        <summary>Import GTSinger recordings</summary>
        <div className="card-body">
          <p className="hint">
            GTSinger (CC BY-NC-SA 4.0) has phoneme-level labels for falsetto, vibrato, breathy and glissando (imported as
            slide). Download the Japanese part with{" "}
            <code>huggingface-cli download GTSinger/GTSinger --repo-type dataset --include "Japanese/*"</code> and enter
            that folder.
          </p>
          <div className="row">
            <input
              className="grow"
              aria-label="GTSinger folder"
              placeholder="C:\path\to\GTSinger\Japanese"
              value={gtsRoot}
              onChange={(e) => setGtsRoot(e.target.value)}
            />
            <button disabled={!gtsRoot || importing} onClick={importGts}>
              {importing && <LoaderCircle size={14} className="spin" />} Import
            </button>
          </div>
          {importMsg && <p className="hint" role="status">{importMsg}</p>}
        </div>
      </details>
    </div>
  );
}

const STATUS: Record<ClipStatus, string> = { new: "New", in_progress: "In progress", done: "Done" };

export function ProjectPage() {
  const { pid } = useParams();
  const nav = useNavigate();
  const [project, setProject] = useState<Project | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [over, setOver] = useState(false);
  const [singer, setSinger] = useState("");
  const [song, setSong] = useState("");
  const [busy, setBusy] = useState(false);
  const [editLabels, setEditLabels] = useState(false);
  const [filter, setFilter] = useState("");
  const [status, setStatus] = useState<ClipStatus | "all">("all");
  const [page, setPage] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const load = () =>
    pid &&
    api
      .project(pid)
      .then(setProject)
      .catch((e) => setError(String(e)));
  useEffect(() => {
    load();
  }, [pid]); // eslint-disable-line react-hooks/exhaustive-deps

  const all = useMemo(() => project?.clips ?? [], [project]);
  const tally = useMemo(() => {
    const t: Record<ClipStatus, number> = { new: 0, in_progress: 0, done: 0 };
    for (const c of all) t[c.status] = (t[c.status] ?? 0) + 1;
    return t;
  }, [all]);

  if (!pid) return null;
  if (error && !project)
    return (
      <div className="page-state" role="alert">
        <TriangleAlert size={20} />
        <h1>This project couldn’t be opened</h1>
        <p>{error}</p>
        <Link className="button" to="/annotate">All projects</Link>
      </div>
    );
  if (!project)
    return (
      <div className="page-state">
        <LoaderCircle size={20} className="spin" />
        <p>Opening project…</p>
      </div>
    );

  const upload = async () => {
    setBusy(true);
    setError(null);
    try {
      const clips = await api.uploadClips(pid, files, singer, song);
      setFiles([]);
      await load();
      if (clips.length === 1) nav(`/annotate/${pid}/${clips[0].id}`);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  const term = filter.trim().toLowerCase();
  const clips = all.filter(
    (c) => (status === "all" || c.status === status) && (!term || `${c.name} ${c.singer} ${c.song}`.toLowerCase().includes(term)),
  );
  const pages = Math.max(1, Math.ceil(clips.length / PAGE));
  const current = Math.min(page, pages - 1);
  const total = all.reduce((a, c) => a + (c.duration ?? 0), 0);
  const next =
    (project.resume_clip && all.find((c) => c.id === project.resume_clip && c.status !== "done")) ||
    all.find((c) => c.status === "in_progress") ||
    all.find((c) => c.status === "new");

  return (
    <div className="page project-page">
      <nav className="crumbs" aria-label="Breadcrumb">
        <Link to="/annotate">Studio</Link>
        <ChevronRight size={13} aria-hidden="true" />
      </nav>
      <div className="page-head">
        <div>
          <h1>{project.name}</h1>
          <p>
            {all.length} clip{all.length === 1 ? "" : "s"} · {fmtDuration(total)} of audio · {tally.done} done ·{" "}
            {fmtDuration(project.annotated_seconds)} fully annotated
          </p>
        </div>
        <div className="actions">
          {next && (
            <Link className="button primary" to={`/annotate/${pid}/${next.id}`} title={clipTitle(next.name)}>
              Continue annotating <ArrowRight size={14} />
            </Link>
          )}
          <button onClick={() => setEditLabels(true)}>
            <Settings2 size={14} /> Techniques
          </button>
          <Link className="button" to={`/models?project=${pid}`}>
            <Blocks size={14} /> Train a model
          </Link>
          <Popover icon={<Ellipsis size={16} />} caret={false} buttonClass="icon" title="More actions">
            <div className="menu-list">
              <button
                className="danger"
                onClick={async () => {
                  if (confirm(`Delete the project “${project.name}” with all its clips and annotations? This can’t be undone.`)) {
                    await api.deleteProject(pid);
                    nav("/annotate");
                  }
                }}
              >
                <Trash2 size={14} /> Delete project
              </button>
            </div>
          </Popover>
        </div>
      </div>
      {all.length > 0 && (
        <div className="status-strip" aria-label="Clip status">
          {(["done", "in_progress", "new"] as const).map((s) =>
            tally[s] ? <span key={s} className={`seg ${s}`} style={{ flexGrow: tally[s] }} title={`${tally[s]} ${STATUS[s].toLowerCase()}`} /> : null,
          )}
        </div>
      )}
      {error && <p className="callout error" role="alert"><TriangleAlert size={14} />{error}</p>}
      <details className="card add-recordings" open={!all.length || files.length > 0 || undefined}>
        <summary>
          <Plus size={15} /> Add recordings
        </summary>
        <div className="card-body">
          <label
            className={`file-drop ${over ? "over" : ""} ${files.length ? "has-file" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setOver(true);
            }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setOver(false);
              setFiles([...e.dataTransfer.files].filter((f) => AUDIO.test(f.type + f.name)));
            }}
          >
            <input type="file" multiple accept="audio/*" onChange={(e) => setFiles([...(e.target.files ?? [])])} />
            <Upload size={20} />
            <strong>
              {files.length
                ? `${files.length} file${files.length === 1 ? "" : "s"} ready: ${files.map((f) => f.name).join(", ")}`
                : "Drop audio files here, or click to choose"}
            </strong>
            <span>Short clips (10–60 s) of isolated vocals are quickest to annotate.</span>
          </label>
          <div className="form-row">
            <label className="field grow">
              Singer
              <input value={singer} onChange={(e) => setSinger(e.target.value)} placeholder="Who is singing" />
            </label>
            <label className="field grow">
              Song
              <input value={song} onChange={(e) => setSong(e.target.value)} placeholder="Defaults to the file name" />
            </label>
            <button className="primary upload-button" disabled={!files.length || busy} onClick={upload}>
              {busy ? <LoaderCircle size={14} className="spin" /> : <Upload size={14} />}
              {busy ? "Uploading…" : "Upload"}
            </button>
          </div>
          <p className="hint">Singer and song keep validation material unseen during training.</p>
        </div>
      </details>
      <div className="clip-toolbar">
        <h2>Clips</h2>
        <div className="segmented" role="group" aria-label="Filter by status">
          {(["all", "new", "in_progress", "done"] as const).map((s) => (
            <button
              key={s}
              className={status === s ? "chosen" : ""}
              aria-pressed={status === s}
              onClick={() => {
                setStatus(s);
                setPage(0);
              }}
            >
              {s === "all" ? "All" : STATUS[s]} <small className="num">{s === "all" ? all.length : tally[s]}</small>
            </button>
          ))}
        </div>
        <label className="search">
          <Search size={14} />
          <input
            type="search"
            aria-label="Find a clip"
            placeholder="Find by name, singer or song"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value);
              setPage(0);
            }}
          />
        </label>
        <span className="grow" />
        {clips.length > PAGE && (
          <div className="pager">
            <span className="hint num">
              {current * PAGE + 1}–{Math.min((current + 1) * PAGE, clips.length)} of {clips.length}
            </span>
            <button className="icon" aria-label="Previous page" disabled={!current} onClick={() => setPage(current - 1)}>
              <ChevronLeft size={16} />
            </button>
            <button className="icon" aria-label="Next page" disabled={current + 1 >= pages} onClick={() => setPage(current + 1)}>
              <ChevronRight size={16} />
            </button>
          </div>
        )}
      </div>
      {clips.length ? (
        <div className="table-wrap card">
          <table className="table clip-table">
            <thead>
              <tr>
                <th>Clip</th>
                <th>Singer</th>
                <th className="num">Length</th>
                <th>Status</th>
                <th className="num">Annotations</th>
                <th>Reviewed</th>
                <th>Lyrics</th>
                <th aria-label="Analyzer" />
              </tr>
            </thead>
            <tbody>
              {clips.slice(current * PAGE, (current + 1) * PAGE).map((c) => (
                <tr key={c.id} className="clickable" onClick={() => nav(`/annotate/${pid}/${c.id}`)}>
                  <td className="clip-cell">
                    <Link title={c.name} to={`/annotate/${pid}/${c.id}`} onClick={(e) => e.stopPropagation()}>
                      {clipTitle(c.name)}
                    </Link>
                    {(clipContext(c.name, c.singer) || (c.song && c.song !== c.name)) && (
                      <small title={c.name}>{clipContext(c.name, c.singer) || c.song.split("/").at(-1)}</small>
                    )}
                  </td>
                  <td>{c.singer || <span className="faint">—</span>}</td>
                  <td className="num">{fmtDuration(c.duration)}</td>
                  <td>
                    <span className={`badge ${c.status}`}>{STATUS[c.status] ?? c.status}</span>
                    {c.test_set && (
                      <span className="badge accent plain" title="Held out: only used for the final model scores">
                        Test set
                      </span>
                    )}
                  </td>
                  <td className="num">{c.n_annotations}</td>
                  <td className="syms">
                    {c.status === "done" ? (
                      <span className="faint">All</span>
                    ) : (
                      project.labels
                        .filter((l) => c.reviewed?.includes(l.id))
                        .map((l) => (
                          <span key={l.id} style={{ color: l.color }} title={l.name}>
                            {l.symbol}
                          </span>
                        ))
                    )}
                  </td>
                  <td>{c.has_lyrics ? <Check size={15} className="ok-icon" aria-label="Has lyrics" /> : <span className="faint">—</span>}</td>
                  <td className="row-actions">
                    <Link
                      className="button ghost-button"
                      title="View on the Analyzer’s lyric sheet"
                      to={`/analyze/project/${pid}/${c.id}`}
                      onClick={(event) => event.stopPropagation()}
                    >
                      <ArrowUpRight size={14} /> Analyzer
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="card empty-state">
          <h3>{all.length ? "No clips match" : "No clips yet"}</h3>
          <p>{all.length ? "Try another status or search." : "Add recordings above to start annotating."}</p>
          {all.length > 0 && (
            <button
              onClick={() => {
                setFilter("");
                setStatus("all");
              }}
            >
              Clear filters
            </button>
          )}
        </div>
      )}
      {editLabels && (
        <LabelEditor
          labels={project.labels}
          onClose={() => setEditLabels(false)}
          onSave={async (labels) => {
            await api.updateProject(pid, { labels });
            await load();
          }}
        />
      )}
    </div>
  );
}
