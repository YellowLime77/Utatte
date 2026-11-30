import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ChevronDown, Ellipsis, LoaderCircle, Pencil, Play, Square, Star, Trash2, TriangleAlert } from "lucide-react";
import { api } from "../api";
import { Popover } from "../components/Popover";
import { pct, titleCase, usePoll } from "../hooks";
import type { EvalReport, LabelDef, ModelMeta, Project } from "../types";

const ACTIVE = ["preparing", "training", "evaluating"];
const UNITS: Record<string, string> = { singer: "singers", song: "songs", clip: "clips" };

function range(ci: [number, number] | null | undefined) {
  return ci ? `${pct(ci[0])}–${pct(ci[1])}` : null;
}

function heldOut(groups: number | undefined, unit: string | undefined, seconds: number | undefined) {
  const n = groups ?? 0;
  const noun = n === 1 ? (unit ?? "group") : (UNITS[unit ?? ""] ?? `${unit ?? "group"}s`);
  return `${n} ${noun} · ${Math.round(seconds ?? 0)} s`;
}

/** Which clips the headline scores come from, and how far to trust them. */
function ScoreNotes({ d, m }: { d: ModelMeta; m: EvalReport }) {
  const unit = d.data?.split_by as string | undefined;
  const seen: string[] = d.data?.test_seen_singers ?? [];
  if (m.split !== "test") {
    return (
      <p className="callout">
        <TriangleAlert size={14} />
        <span>
          No separate test set, so these scores come from the clips that picked the best epoch and thresholds and run
          high. Mark clips as <b>Test set</b> in the Studio (under Clip details), or add a third singer or song.
        </span>
      </p>
    );
  }
  return (
    <div className="score-notes hint">
      {m.ci?.macro_f1 && (
        <p>
          95% range for segment macro-F1: {range(m.ci.macro_f1)}, resampling test {UNITS[m.ci.unit] ?? m.ci.unit}
          {m.ci.unit === "clip" && " (fewer than 4 test groups, so the real uncertainty is wider)"}.
        </p>
      )}
      {d.tune_metrics && (
        <p>
          Tuning set ({heldOut(d.data?.val_groups?.length, unit, d.data?.val_seconds)}), which picked the epoch and
          thresholds: segment macro-F1 {pct(d.tune_metrics.segment.macro_f1)}.
        </p>
      )}
      {seen.length > 0 && <p>Test singers also in training: {seen.join(", ")}. These scores measure new songs by known voices.</p>}
    </div>
  );
}

function History({ values }: { values: number[] }) {
  if (values.length < 2) return null;
  const w = 260;
  const h = 56;
  const mx = Math.max(...values, 0.01);
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * w},${h - (v / mx) * (h - 6) - 3}`).join(" ");
  const best = values.indexOf(Math.max(...values));
  return (
    <figure className="history">
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Tuning-set macro-F1 per epoch">
        <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth={1.6} strokeLinejoin="round" />
        <circle
          cx={(best / (values.length - 1)) * w}
          cy={h - (values[best] / mx) * (h - 6) - 3}
          r={3}
          fill="var(--accent)"
        />
      </svg>
      <figcaption className="hint">
        Tuning-set macro-F1 per epoch · best {pct(values[best])} at epoch {best + 1}
      </figcaption>
    </figure>
  );
}

function TrainForm({
  projects,
  models,
  onStarted,
  preselect,
}: {
  projects: Project[];
  models: ModelMeta[];
  onStarted: () => void;
  preselect: string | null;
}) {
  const [sel, setSel] = useState<string[]>(preselect ? [preselect] : []);
  const [labelSel, setLabelSel] = useState<string[] | null>(null);
  const [name, setName] = useState("");
  const [ssl, setSsl] = useState("mert-95m");
  const [epochs, setEpochs] = useState(60);
  const [init, setInit] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const labels: LabelDef[] = useMemo(() => {
    const out = new Map<string, LabelDef>();
    for (const p of projects) if (sel.includes(p.id)) for (const l of p.labels) if (!out.has(l.id)) out.set(l.id, l);
    return [...out.values()];
  }, [projects, sel]);
  const chosen = (labelSel ?? labels.map((l) => l.id)).filter((id) => labels.some((l) => l.id === id));
  const seconds = projects.filter((p) => sel.includes(p.id)).reduce((a, p) => a + (p.annotated_seconds ?? 0), 0);

  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.train({ projects: sel, labels: chosen, name, ssl, epochs, init_from: init || null });
      onStarted();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <form
      className="card train-form"
      onSubmit={(e) => {
        e.preventDefault();
        void start();
      }}
    >
      <div className="card-head">
        <h2>Train a detector</h2>
      </div>
      <div className="card-body">
        <fieldset>
          <legend>Projects</legend>
          {projects.length ? (
            <div className="check-list">
              {projects.map((p) => (
                <label key={p.id} className="check">
                  <input
                    type="checkbox"
                    checked={sel.includes(p.id)}
                    onChange={(e) => setSel((s) => (e.target.checked ? [...s, p.id] : s.filter((x) => x !== p.id)))}
                  />
                  <span className="grow">{p.name}</span>
                  <span className="hint num">
                    {p.n_clips ?? 0} clips · {p.n_done ?? 0} done
                  </span>
                </label>
              ))}
            </div>
          ) : (
            <p className="hint">
              <Link to="/annotate">Create a project</Link> and annotate some clips first.
            </p>
          )}
        </fieldset>
        <fieldset>
          <legend>Techniques</legend>
          {labels.length ? (
            <div className="chip-checks">
              {labels.map((l) => (
                <label key={l.id} className={`chip-check ${chosen.includes(l.id) ? "on" : ""}`} style={{ "--c": l.color } as React.CSSProperties}>
                  <input
                    type="checkbox"
                    checked={chosen.includes(l.id)}
                    onChange={(e) => setLabelSel(e.target.checked ? [...chosen, l.id] : chosen.filter((x) => x !== l.id))}
                  />
                  <span className="chip-symbol" aria-hidden="true">{l.symbol}</span>
                  {l.name.split(" (")[0]}
                </label>
              ))}
            </div>
          ) : (
            <p className="hint">Choose a project to see its techniques.</p>
          )}
        </fieldset>
        <div className="form-grid">
          <label className="field span-2">
            Audio encoder
            <select value={ssl} onChange={(e) => setSsl(e.target.value)}>
              <option value="mert-95m">MERT-v1-95M · music, recommended</option>
              <option value="wavlm-base-plus">WavLM Base+ · speech</option>
              <option value="none">None · spectrogram and pitch only, fastest</option>
            </select>
          </label>
          <label className="field">
            Warm start
            <select value={init} onChange={(e) => setInit(e.target.value)}>
              <option value="">From scratch</option>
              {models
                .filter((m) => m.ready)
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    From {m.name}
                  </option>
                ))}
            </select>
          </label>
          <label className="field">
            Epochs
            <input type="number" min={5} max={300} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} />
          </label>
          <label className="field">
            Name
            <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. my labels v1" />
          </label>
        </div>
        <p className="hint">
          Whole singers (or songs, with fewer than 3 singers) are held out twice: a tuning set picks the best epoch and
          each technique’s threshold, and a test set gives the final scores. Mark clips as Test set in the Studio to keep
          the same test set across runs. Clips count only for techniques marked as fully annotated.
          {seconds > 0 && ` Fully annotated audio in this selection: ${Math.round(seconds)} s.`}
        </p>
        {error && <p className="callout error" role="alert"><TriangleAlert size={14} />{error}</p>}
        <div className="row">
          <button className="primary big" disabled={!sel.length || !chosen.length || busy}>
            {busy ? <LoaderCircle size={15} className="spin" /> : <Play size={14} />} Start training
          </button>
        </div>
      </div>
    </form>
  );
}

function ModelCard({
  m,
  isDefault,
  labels,
  onChanged,
}: {
  m: ModelMeta;
  isDefault: boolean;
  labels: Record<string, LabelDef>;
  onChanged: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [detail, setDetail] = useState<ModelMeta | null>(null);
  const active = ACTIVE.includes(m.status);
  const load = async () => setDetail(await api.model(m.id));
  usePoll(load, 2000, open || active);
  const d = detail ?? m;
  const hist = d.history ?? [];
  const labelName = (id: string) => labels[id]?.name.split(" (")[0] ?? id;
  const hasSplits = Object.keys(d.split_thresholds ?? {}).length > 0;
  return (
    <article className={`card model-card ${isDefault ? "is-default" : ""}`}>
      <div className="model-head">
        <div className="grow">
          <h3>
            {d.name}
            {isDefault && (
              <span className="badge accent plain">
                <Star size={11} /> Default
              </span>
            )}
          </h3>
          <p className="hint">
            {new Date(d.created * 1000).toLocaleString()} · encoder {d.train_config?.ssl ?? "none"} ·{" "}
            {(d.label_ids ?? []).map(labelName).join(", ")}
          </p>
        </div>
        <span className={`badge ${d.status}`}>{titleCase(d.status)}</span>
      </div>
      {active && (
        <div className="model-progress">
          <div className="progress">
            <div style={{ width: `${((d.epoch ?? 0) / (d.epochs || 1)) * 100}%` }} />
          </div>
          <p className="hint">
            {d.status === "preparing" ? (d.progress ?? "Preparing data…") : `Epoch ${d.epoch ?? 0} of ${d.epochs ?? "?"}`}
            {d.best?.score != null && ` · best tuning-set macro-F1 ${pct(d.best.score)} (epoch ${d.best.epoch})`}
          </p>
        </div>
      )}
      {d.status === "failed" && <p className="callout error"><TriangleAlert size={14} />{d.error}</p>}
      {d.metrics && (
        <dl className="scores">
          <div>
            <dt>Segment macro-F1</dt>
            <dd className="num">
              {pct(d.metrics.segment.macro_f1)}
              {d.metrics.split === "test" && d.metrics.ci?.macro_f1 && (
                <small className="score-range">{range(d.metrics.ci.macro_f1)}</small>
              )}
            </dd>
          </div>
          <div>
            <dt>Event macro-F1</dt>
            <dd className="num">{pct(d.metrics.event?.macro_f1)}</dd>
          </div>
          <div>
            <dt>Mean AP</dt>
            <dd className="num">{pct(d.metrics.mean_ap)}</dd>
          </div>
          <div>
            <dt>{d.metrics.split === "test" ? "Scored on test set" : "Scored on tuning set"}</dt>
            <dd>
              {d.metrics.split === "test"
                ? heldOut(d.data?.test_groups?.length, d.data?.split_by, d.data?.test_seconds)
                : heldOut(d.data?.val_groups?.length, d.data?.split_by, d.data?.val_seconds)}
            </dd>
          </div>
        </dl>
      )}
      {d.metrics && <ScoreNotes d={d} m={d.metrics} />}
      <div className="row model-actions">
        {d.ready && !isDefault && (
          <button
            onClick={async () => {
              await api.setSettings({ default_model: m.id });
              onChanged();
            }}
            title="Use this model for new analyses"
          >
            <Star size={14} /> Make default
          </button>
        )}
        {active && (
          <button onClick={() => api.stopTraining(m.id)} title="Stop now and keep the best epoch so far">
            <Square size={13} /> Stop training
          </button>
        )}
        <button className="ghost-button" onClick={() => setOpen(!open)} aria-expanded={open}>
          <ChevronDown size={14} className={open ? "flip" : ""} /> {open ? "Hide details" : "Per-technique scores"}
        </button>
        <span className="grow" />
        <Popover icon={<Ellipsis size={16} />} caret={false} buttonClass="icon" title="More actions">
          {(close) => (
            <div className="menu-list">
              <button
                onClick={async () => {
                  close();
                  const n = prompt("Model name", d.name);
                  if (n) {
                    await api.renameModel(m.id, n);
                    onChanged();
                  }
                }}
              >
                <Pencil size={14} /> Rename
              </button>
              {!active && (
                <button
                  className="danger"
                  onClick={async () => {
                    close();
                    if (confirm(`Delete the model “${d.name}”? This can’t be undone.`)) {
                      await api.deleteModel(m.id);
                      onChanged();
                    }
                  }}
                >
                  <Trash2 size={14} /> Delete
                </button>
              )}
            </div>
          )}
        </Popover>
      </div>
      {open && (
        <div className="model-details">
          <History values={hist.map((h) => h.val_macro_f1 ?? 0)} />
          {d.metrics && (
            <div className="table-wrap">
              <table className="table compact">
                <thead>
                  <tr>
                    <th>Technique</th>
                    <th className="num">Threshold</th>
                    <th className="num">Precision</th>
                    <th className="num">Recall</th>
                    <th className="num">Segment F1</th>
                    {d.metrics.split === "test" && <th className="num">95% range</th>}
                    <th className="num">Event F1</th>
                    {hasSplits && (
                      <th className="num" title="Onset-head level at which back-to-back events are split">Split at</th>
                    )}
                    <th className="num">AP</th>
                    <th className="num">Training positives</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(d.metrics.per_class).map(([lid, c]) => (
                    <tr key={lid}>
                      <td>
                        {labels[lid] && (
                          <span className="table-symbol" style={{ color: labels[lid].color }} aria-hidden="true">
                            {labels[lid].symbol}
                          </span>
                        )}
                        {labelName(lid)}
                      </td>
                      <td className="num">{c.threshold.toFixed(3)}</td>
                      <td className="num">{pct(c.segment.precision)}</td>
                      <td className="num">{pct(c.segment.recall)}</td>
                      <td className="num strong">{pct(c.segment.f1)}</td>
                      {d.metrics?.split === "test" && <td className="num">{range(c.segment_ci) ?? "–"}</td>}
                      <td className="num">{pct(c.event?.f1)}</td>
                      {hasSplits && <td className="num">{c.split != null ? c.split.toFixed(1) : "–"}</td>}
                      <td className="num">{pct(c.ap)}</td>
                      <td className="num">{d.data?.positives_seconds?.[lid] ?? "–"} s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="hint">
            Low recall: raise the Analyzer’s sensitivity or add examples. Low precision usually means inconsistent
            boundaries or a technique that overlaps another.
          </p>
          {d.log_tail && (
            <details>
              <summary>Training log</summary>
              <pre className="log">{d.log_tail}</pre>
            </details>
          )}
        </div>
      )}
    </article>
  );
}

export function ModelsPage() {
  const [params] = useSearchParams();
  const [models, setModels] = useState<ModelMeta[] | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [def, setDef] = useState<string | null>(null);
  const [error, setError] = useState("");
  const load = async () => {
    try {
      setModels(await api.models());
      setDef((await api.settings()).default_model ?? null);
    } catch (e) {
      setError(String(e));
    }
  };
  useEffect(() => {
    load();
    api.projects().then(setProjects).catch(() => {});
  }, []);
  const anyActive = (models ?? []).some((m) => ACTIVE.includes(m.status));
  usePoll(load, 3000, anyActive);
  const labels = useMemo(() => {
    const out: Record<string, LabelDef> = {};
    for (const p of projects) for (const l of p.labels) out[l.id] ??= l;
    return out;
  }, [projects]);
  return (
    <div className="page models-page">
      <div className="page-head">
        <div>
          <h1>Models</h1>
          <p>Train detectors on your annotated projects. The default model runs new Analyzer analyses; any trained model can pre-label clips in the Studio.</p>
        </div>
      </div>
      {error && <p className="callout error" role="alert"><TriangleAlert size={14} />{error}</p>}
      <div className="models-grid">
        <TrainForm projects={projects} models={models ?? []} onStarted={load} preselect={params.get("project")} />
        <section className="model-library" aria-label="Detectors">
          <h2>Detectors</h2>
          {models === null ? (
            <div className="empty-state"><LoaderCircle size={20} className="spin" /></div>
          ) : models.length ? (
            models.map((m) => <ModelCard key={m.id} m={m} isDefault={m.id === def} labels={labels} onChanged={load} />)
          ) : (
            <div className="card empty-state">
              <h3>No detectors yet</h3>
              <p>Until you train one, the Studio and Analyzer use the built-in pitch rules.</p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
