import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Link, NavLink, Route, Routes, useNavigate, useParams } from "react-router-dom";
import { Activity, AudioLines, Blocks, FolderOpen, LoaderCircle } from "lucide-react";
import { api } from "./api";
import { AnalyzePage } from "./pages/AnalyzePage";
import { AnnotatedClipPage } from "./pages/AnnotatedClipPage";
import { ClipEditor } from "./pages/ClipEditor";
import { ModelsPage } from "./pages/ModelsPage";
import { ProjectPage, ProjectsPage } from "./pages/ProjectsPage";
import "./styles.css";
import "./studio.css";
import "./analyzer.css";
import "./pages.css";

function Resume() {
  const navigate = useNavigate();
  useEffect(() => {
    let active = true;
    const last = localStorage.getItem("utatte.lastClip");
    api
      .projects()
      .then((projects) => {
        if (!active) return;
        const p = projects.find((p) => p.n_clips);
        const match = last?.match(/^\/annotate\/([\w-]+)\/([\w-]+)$/);
        const target =
          match && projects.some((p) => p.id === match[1])
            ? last!
            : p?.resume_clip
              ? `/annotate/${p.id}/${p.resume_clip}`
              : "/annotate";
        navigate(target, { replace: true });
      })
      .catch(() => active && navigate("/annotate", { replace: true }));
    return () => {
      active = false;
    };
  }, [navigate]);
  return (
    <div className="page-state">
      <LoaderCircle size={20} className="spin" />
      <p>Opening your last clip…</p>
    </div>
  );
}
function EditorRoute() {
  const { pid, cid } = useParams();
  return <ClipEditor key={pid + "/" + cid} />;
}
function AnalysisRoute() {
  const { sid, pid, cid } = useParams();
  if (pid && cid) return <AnnotatedClipPage key={pid + "/" + cid} pid={pid} cid={cid} />;
  return <AnalyzePage key={sid ?? "new"} />;
}
function NotFound() {
  return (
    <div className="page-state">
      <h1>Nothing here</h1>
      <p>This address doesn’t match a page in Utatte.</p>
      <Link className="button" to="/annotate">Go to the Studio</Link>
    </div>
  );
}
function App() {
  const [device, setDevice] = useState("");
  useEffect(() => {
    api
      .health()
      .then((h) => setDevice(h.device))
      .catch(() => setDevice("offline"));
  }, []);
  const engine =
    device === "cuda" ? "GPU engine" : device === "cpu" ? "CPU engine" : device === "offline" ? "Server offline" : "Connecting…";
  return (
    <BrowserRouter>
      <header className="topbar">
        <Link to="/" className="brand" aria-label="Utatte home">
          <span className="brand-icon">
            <AudioLines size={18} strokeWidth={2.5} />
          </span>
          Utatte
          <small lang="ja">歌って</small>
        </Link>
        <nav aria-label="Workspaces">
          <NavLink to="/annotate">
            <FolderOpen size={15} /> Studio
          </NavLink>
          <NavLink to="/analyze">
            <Activity size={15} /> Analyzer
          </NavLink>
          <NavLink to="/models">
            <Blocks size={15} /> Models
          </NavLink>
        </nav>
        <span className="grow" />
        <span
          className="engine"
          title={device === "offline" ? "The Utatte server isn’t responding" : "Where detection and analysis run"}
        >
          <i className={device === "offline" ? "offline" : device ? "" : "connecting"} />
          <span>{engine}</span>
        </span>
      </header>
      <Routes>
        <Route path="/" element={<Resume />} />
        <Route path="/annotate" element={<ProjectsPage />} />
        <Route path="/annotate/:pid" element={<ProjectPage />} />
        <Route path="/annotate/:pid/:cid" element={<EditorRoute />} />
        <Route path="/analyze" element={<AnalysisRoute />} />
        <Route path="/analyze/:sid" element={<AnalysisRoute />} />
        <Route path="/analyze/project/:pid/:cid" element={<AnalysisRoute />} />
        <Route path="/models" element={<ModelsPage />} />
        <Route path="*" element={<NotFound />} />
      </Routes>
    </BrowserRouter>
  );
}
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
