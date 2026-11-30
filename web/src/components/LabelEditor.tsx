import { useRef, useEffect, useState } from "react";
import { Check, Plus, X, Search, SlidersHorizontal, Trash2 } from "lucide-react";
import { anchors, positionNames } from "../notation";
import type { LabelDef } from "../types";

const groups: Record<string, string> = {
  Music: "∿ ≋ 〽 ∽ ≈ ∾ ⌒ ⏜ ⏝ ⤴ ⤵ ♩ ♪ ♫ ♬ ♭ ♮ ♯ 𝄞 𝄢 𝄐 𝄆 𝄇 𝄋 𝄌 𝄪 𝄫 ♩ ♬ ʔ ʰ ᵐ ⁿ ᶠ ᵉ ᵖ",
  Arrows: Array.from({ length: 112 }, (_, i) => String.fromCodePoint(0x2190 + i)).join(" "),
  Shapes: Array.from({ length: 96 }, (_, i) => String.fromCodePoint(0x25a0 + i)).join(" "),
  Symbols:
    "★ ☆ ✦ ✧ ✩ ✪ ✫ ✬ ✭ ✮ ✯ ✰ ✱ ✲ ✳ ✴ ✵ ✶ ✷ ✸ ✹ ✺ ✻ ✼ ✽ ✾ ✿ ❀ ❁ ❂ ❃ ❄ ❅ ❆ ❇ ❈ ❉ ❊ ❋ ☀ ☁ ☂ ☃ ☄ ☉ ☾ ☽ ☼ ☊ ☋ ☍ ☌ ⚡ ⚙ ⚑ ⚐ ✂ ✚ ✛ ✜ ✢ ✣ ✤ ✥ ∞ ∆ ∇ ⊕ ⊗ ⊙ ≡ ∫ ∮ ∝ ∧ ∨ α β γ δ ε θ λ μ π σ φ ψ ω",
  Emoji: "🎤 🎧 🎵 🎶 🎼 🎹 🎸 🎻 🥁 🎺 🪈 🪕 🔔 🌊 🌙 💧 🔥 💨 🍃 🫧 ⚡ 🌀 🪶 ⛰️ 🎯 💫 🟢 🟣 🔷 🔶 🔺 🟥 💎",
};
const colors = [
  "#69e0ba",
  "#59c9d3",
  "#61abff",
  "#8c92ff",
  "#af85ef",
  "#d78beb",
  "#ef87b0",
  "#fd818c",
  "#ee9870",
  "#e5c475",
  "#a9d479",
  "#8babb6",
];
function newType(rows: LabelDef[]): LabelDef {
  let n = rows.length + 1;
  while (rows.some((l) => l.id === `technique_${n}`)) n++;
  return {
    id: `technique_${n}`,
    name: "New technique",
    symbol: "∿",
    color: colors[rows.length % colors.length],
    category: "pitch",
    anchor: "span",
    min_duration: 0.05,
    merge_gap: 0.05,
  };
}
export function LabelEditor({
  labels,
  onSave,
  onClose,
  create = false,
}: {
  labels: LabelDef[];
  create?: boolean;
  onSave: (l: LabelDef[]) => Promise<void>;
  onClose: () => void;
}) {
  const [rows, setRows] = useState(() => (create ? [...labels, newType(labels)] : labels.map((l) => ({ ...l }))));
  const [idx, setIdx] = useState(create ? labels.length : 0);
  const [group, setGroup] = useState("Music");
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  const row = rows[idx];
  const patch = (p: Partial<LabelDef>) => setRows((old) => old.map((l, i) => (i === idx ? { ...l, ...p } : l)));
  const add = () => {
    setQuery("");
    setRows([...rows, newType(rows)]);
    setIdx(rows.length);
  };
  const save = async () => {
    if (rows.some((r) => !r.name.trim() || !r.symbol.trim())) return setError("Give each technique a name and icon.");
    setBusy(true);
    try {
      await onSave(rows);
      onClose();
    } catch (e) {
      setError(String(e));
      setBusy(false);
    }
  };
  return (
    <dialog
      ref={dialog}
      className="sheet type-dialog"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onClose();
      }}
    >
      <header className="sheet-head">
        <SlidersHorizontal size={18} />
        <h2>Technique types</h2>
        <button className="icon" aria-label="Close" disabled={busy} onClick={onClose}>
          <X size={16} />
        </button>
      </header>
      <div className="type-body">
        <aside>
          <label className="search">
            <Search size={14} />
            <input aria-label="Find technique" placeholder="Find technique" value={query} onChange={(e) => setQuery(e.target.value)} />
          </label>
          <button className="add-type" onClick={add}>
            <Plus size={14} /> New type
          </button>
          {rows.map(
            (l, i) =>
              l.name.toLowerCase().includes(query.toLowerCase()) && (
                <button className={idx === i ? "type-item selected" : "type-item"} key={l.id} onClick={() => setIdx(i)}>
                  <b style={{ color: l.color }}>{l.symbol}</b>
                  <span>{l.name}</span>
                </button>
              ),
          )}
        </aside>
        {row && (
          <section>
            <div className="type-preview" style={{ "--c": row.color } as React.CSSProperties}>
              <span className="symbol-box">{row.symbol}</span>
              <div>
                <strong>{row.name || "Untitled technique"}</strong>
                <small>{[row.name_ja, row.category === "pitch" ? "Pitch contour" : "Timbre region"].filter(Boolean).join(" · ")}</small>
              </div>
            </div>
            <div className="field-grid">
              <label>
                Name
                <input value={row.name} onChange={(e) => patch({ name: e.target.value })} />
              </label>
              <label>
                Japanese name
                <input value={row.name_ja ?? ""} onChange={(e) => patch({ name_ja: e.target.value })} />
              </label>
              <label>
                Layer
                <select
                  aria-label="Layer"
                  value={row.category}
                  onChange={(e) => patch({ category: e.target.value as LabelDef["category"] })}
                >
                  <option value="pitch">Pitch contour</option>
                  <option value="timbre">Timbre region</option>
                </select>
              </label>
              <label>
                Symbol on the lyrics
                <select
                  aria-label="Symbol on the lyrics"
                  value={row.anchor}
                  onChange={(e) => patch({ anchor: e.target.value as LabelDef["anchor"] })}
                >
                  {anchors.map((a) => (
                    <option key={a} value={a}>
                      {positionNames[a]}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="section-caption">Icon</div>
            <div className="row">
              <select aria-label="Icon family" value={group} onChange={(e) => setGroup(e.target.value)}>
                {Object.keys(groups).map((g) => (
                  <option key={g}>{g}</option>
                ))}
              </select>
              <input
                aria-label="Custom icon"
                className="symbol-input"
                value={row.symbol}
                onChange={(e) => patch({ symbol: e.target.value })}
                maxLength={12}
                title="Type or paste a symbol"
              />
            </div>
            <div className="glyphs">
              {[...new Set(groups[group].split(" "))].map((g) => (
                <button
                  key={g}
                  aria-label={`Use ${g} icon`}
                  className={row.symbol === g ? "chosen" : ""}
                  onClick={() => patch({ symbol: g })}
                >
                  {g}
                </button>
              ))}
            </div>
            <div className="section-caption">Color</div>
            <div className="swatches">
              {colors.map((c) => (
                <button key={c} aria-label={`Use ${c}`} style={{ background: c }} onClick={() => patch({ color: c })}>
                  {c === row.color && <Check size={13} />}
                </button>
              ))}
              <input
                type="color"
                aria-label="Custom color"
                value={row.color}
                onChange={(e) => patch({ color: e.target.value })}
              />
            </div>
            <div className="field-grid">
              <label>
                Detector minimum (s)
                <input
                  type="number"
                  min="0"
                  step=".01"
                  value={row.min_duration ?? 0.05}
                  onChange={(e) => patch({ min_duration: Math.max(0, +e.target.value) })}
                />
              </label>
            </div>
            <label>
              Description
              <input value={row.description ?? ""} onChange={(e) => patch({ description: e.target.value })} />
            </label>
            <button
              className="ghost-button danger"
              onClick={() => {
                if (!confirm(`Remove ${row.name} from this project’s techniques? Its annotations stay saved in the clips but are hidden until the type is added back.`)) return;
                setRows(rows.filter((_, i) => i !== idx));
                setIdx(Math.max(0, idx - 1));
              }}
            >
              <Trash2 size={13} /> Remove type
            </button>
          </section>
        )}
      </div>
      <footer className="sheet-foot">
        {error && (
          <span className="error" role="alert">
            {error}
          </span>
        )}
        <span className="grow" />
        <button className="ghost-button" onClick={onClose} disabled={busy}>
          Cancel
        </button>
        <button className="primary" onClick={save} disabled={busy || !rows.length}>
          Save changes
        </button>
      </footer>
    </dialog>
  );
}
