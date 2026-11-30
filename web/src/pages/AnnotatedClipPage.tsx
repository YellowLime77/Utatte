import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ChevronRight, LoaderCircle, SquarePen, TriangleAlert } from "lucide-react";
import { api } from "../api";
import { usePlayer } from "../audio";
import { RecordingViewer } from "../components/RecordingViewer";
import { fmtDuration, usePoll } from "../hooks";
import { attachToLyrics, clipTitle, flattenMorae } from "../notation";
import type { AnalysisData, Clip, Job, LabelDef, LyricToken, Project, Spectrogram, ViewerEvent } from "../types";

function annotatedResult(clip: Clip, labels: LabelDef[]) {
  const lyrics: LyricToken[] = clip.lyrics?.length ? clip.lyrics : (clip.lyrics_text ?? "")
    .split(/\r?\n/)
    .map((surface, line) => ({ surface, line, reading: "", morae: [] }))
    .filter((token) => token.surface.trim());
  const units = flattenMorae(lyrics);
  const byLabel = new Map(labels.map((label) => [label.id, label]));
  const events = (clip.annotations ?? []).filter(r => r.end > r.start).map((region): ViewerEvent => ({
    ...region, source: region.source ?? "manual", ...attachToLyrics(units, region, byLabel.get(region.label)),
  })).sort((a, b) => a.start - b.start || a.end - b.end);
  return { language: clip.language, labels, lyrics, events };
}

export function AnnotatedClipPage({ pid, cid }: { pid: string; cid: string }) {
  const [project, setProject] = useState<Project | null>(null);
  const [clip, setClip] = useState<Clip | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisData | null>(null);
  const [spec, setSpec] = useState<Spectrogram | null>(null);
  const [error, setError] = useState("");
  const player = usePlayer(clip ? api.clipAudioUrl(pid, cid) : null);

  useEffect(() => {
    let active = true;
    Promise.all([api.project(pid), api.clip(pid, cid)])
      .then(([project, clip]) => {
        if (!active) return;
        setProject(project);
        setClip(clip);
        setJob(clip.analysis_job ?? null);
      })
      .catch((e) => active && setError(String(e)));
    return () => {
      active = false;
    };
  }, [pid, cid]);

  const preparing = job?.status === "queued" || job?.status === "running";
  usePoll(async () => {
    if (!job) return;
    try {
      setJob(await api.job(job.id));
    } catch (e) {
      setJob(null);
      setError(String(e));
    }
  }, 1000, preparing);

  const ready = clip?.analysis_ready || job?.status === "done";
  useEffect(() => {
    if (!ready) return;
    let active = true;
    const onError = (e: unknown) => active && setError(String(e));
    api.clipAnalysis(pid, cid).then((value) => active && setAnalysis(value)).catch(onError);
    api.clipSpectrogram(pid, cid).then((value) => active && setSpec(value)).catch(onError);
    return () => {
      active = false;
    };
  }, [pid, cid, ready]);

  const result = useMemo(() => clip && project && annotatedResult(clip, project.labels), [clip, project]);
  const duration = analysis?.duration || player.duration || clip?.duration || 0;
  return (
    <div className="viewer-page">
      <header className="viewer-header">
        <nav className="crumbs" aria-label="Breadcrumb">
          <Link to="/annotate">Studio</Link>
          <ChevronRight size={13} aria-hidden="true" />
          {project && <Link to={`/annotate/${pid}`}>{project.name}</Link>}
          {project && <ChevronRight size={13} aria-hidden="true" />}
        </nav>
        <div className="viewer-heading">
          <h1 title={clip?.name}>{clip ? clipTitle(clip.name) : "Loading…"}</h1>
          {clip && result && (
            <p>
              {[clip.singer, fmtDuration(duration), `${result.events.length} annotation${result.events.length === 1 ? "" : "s"}`]
                .filter(Boolean)
                .join(" · ")}
            </p>
          )}
        </div>
        <span className="grow" />
        {clip && (
          <Link className="button primary" to={`/annotate/${pid}/${cid}`}>
            <SquarePen size={14} /> Edit in Studio
          </Link>
        )}
      </header>
      {error && <p className="callout error viewer-alert" role="alert"><TriangleAlert size={14} />{error}</p>}
      {job?.status === "failed" && (
        <p className="callout error viewer-alert" role="alert"><TriangleAlert size={14} />{job.error || "Audio analysis failed."}</p>
      )}
      {preparing && (
        <p className="callout info viewer-alert" role="status">
          <LoaderCircle size={14} className="spin" />
          {job.message || "Preparing pitch and spectrogram…"}
        </p>
      )}
      {!result && !error && (
        <div className="page-state">
          <LoaderCircle size={20} className="spin" />
          <p>Opening clip…</p>
        </div>
      )}
      {clip && project && result && (
        <RecordingViewer result={result} duration={duration} player={player} analysis={analysis} spec={spec} showAnnotationLanes />
      )}
    </div>
  );
}
