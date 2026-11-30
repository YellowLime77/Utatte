import { createContext, useContext, useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { X } from "lucide-react";
import { usePreference } from "../hooks";

/**
 * The Studio has a fixed arrangement: technique palette on the left, inspector
 * on the right, and the annotation/lyrics list under the timeline. Panels can
 * be shown, hidden and resized; the browser remembers both.
 */
export type Panel = "techniques" | "inspector" | "activity";
export const panelTitles: Record<Panel, string> = {
  techniques: "Passes",
  inspector: "Inspector",
  activity: "Annotations & lyrics",
};
const side: Record<Panel, "left" | "right" | "bottom"> = { techniques: "left", inspector: "right", activity: "bottom" };
const defaultSizes: Record<Panel, number> = { techniques: 232, inspector: 276, activity: 250 };
const minSize: Record<Panel, number> = { techniques: 180, inspector: 220, activity: 110 };

function useMedia(query: string) {
  const [match, setMatch] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const media = window.matchMedia(query);
    const update = () => setMatch(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [query]);
  return match;
}

export function useStudioLayout() {
  const defaults = {
    sizes: defaultSizes,
    visible: {
      techniques: window.innerWidth >= 900,
      inspector: window.innerWidth >= 1180,
      activity: window.innerHeight >= 520,
    },
  };
  const [layout, setLayout] = usePreference("utatte.studio.layout.v2", defaults);
  // On narrow windows the side panels float over the timeline. They start
  // closed there, close each other, and don't change the saved desktop layout.
  const overlay: Record<Panel, boolean> = {
    techniques: useMedia("(max-width: 900px)"),
    inspector: useMedia("(max-width: 1100px)"),
    activity: false,
  };
  const [floating, setFloating] = useState<Record<Panel, boolean>>({ techniques: false, inspector: false, activity: false });
  const visible = {} as Record<Panel, boolean>;
  for (const panel of Object.keys(side) as Panel[]) visible[panel] = overlay[panel] ? floating[panel] : layout.visible[panel];
  const show = (panel: Panel, value: boolean) => {
    if (overlay[panel]) {
      setFloating((old) => {
        const next = { ...old, [panel]: value };
        if (value) for (const other of Object.keys(side) as Panel[]) if (other !== panel && overlay[other]) next[other] = false;
        return next;
      });
    } else setLayout((old) => ({ ...old, visible: { ...old.visible, [panel]: value } }));
  };
  const toggle = (panel: Panel) => show(panel, !visible[panel]);
  const resize = (panel: Panel, value: number) =>
    setLayout((old) => ({ ...old, sizes: { ...old.sizes, [panel]: Math.round(value) } }));
  return { sizes: layout.sizes, visible, overlay, show, toggle, resize, reset: () => setLayout(defaults) };
}

type Workspace = ReturnType<typeof useStudioLayout>;
const WorkspaceContext = createContext<Workspace | null>(null);

export function StudioWorkspace({ layout, children }: { layout: Workspace; children: ReactNode }) {
  const style: Record<string, string> = {};
  for (const panel of Object.keys(side) as Panel[]) {
    style[`--pane-${side[panel]}`] = layout.visible[panel] ? `${layout.sizes[panel] ?? defaultSizes[panel]}px` : "0px";
  }
  return (
    <WorkspaceContext.Provider value={layout}>
      <div className="studio-body" style={style as CSSProperties}>
        {children}
      </div>
    </WorkspaceContext.Provider>
  );
}

export function HidePanel({ panel }: { panel: Panel }) {
  const layout = useContext(WorkspaceContext)!;
  return (
    <button
      className="icon pane-close"
      aria-label={`Hide ${panelTitles[panel]}`}
      title={`Hide ${panelTitles[panel]}`}
      onClick={() => layout.show(panel, false)}
    >
      <X size={14} />
    </button>
  );
}

export function Pane({ panel, children }: { panel: Panel; children: ReactNode }) {
  const layout = useContext(WorkspaceContext)!;
  const start = useRef<{ pointer: number; size: number } | null>(null);
  if (!layout.visible[panel]) return null;
  const dock = side[panel];
  const vertical = dock !== "bottom";
  const direction = dock === "left" ? 1 : -1;
  const clamp = (value: number, pane: HTMLElement) => {
    const body = pane.parentElement!;
    const max = vertical ? body.clientWidth * 0.42 : body.clientHeight * 0.62;
    return Math.min(max, Math.max(minSize[panel], value));
  };
  const size = layout.sizes[panel] ?? defaultSizes[panel];
  return (
    <div className={`pane pane-${dock}`} data-panel={panel}>
      {children}
      <div
        className="pane-resizer"
        role="separator"
        tabIndex={0}
        aria-label={`Resize ${panelTitles[panel]}`}
        aria-orientation={vertical ? "vertical" : "horizontal"}
        aria-valuenow={size}
        aria-valuemin={minSize[panel]}
        title="Drag to resize · double-click to reset"
        onDoubleClick={() => layout.resize(panel, defaultSizes[panel])}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          const pane = e.currentTarget.parentElement!;
          start.current = { pointer: vertical ? e.clientX : e.clientY, size: vertical ? pane.clientWidth : pane.clientHeight };
        }}
        onPointerMove={(e) => {
          if (!start.current) return;
          const delta = (vertical ? e.clientX : e.clientY) - start.current.pointer;
          layout.resize(panel, clamp(start.current.size + direction * delta, e.currentTarget.parentElement!));
        }}
        onLostPointerCapture={() => {
          start.current = null;
        }}
        onKeyDown={(e) => {
          const grow = dock === "left" ? "ArrowRight" : dock === "right" ? "ArrowLeft" : "ArrowUp";
          const shrink = dock === "left" ? "ArrowLeft" : dock === "right" ? "ArrowRight" : "ArrowDown";
          if (e.key !== grow && e.key !== shrink) return;
          e.preventDefault();
          e.stopPropagation();
          const pane = e.currentTarget.parentElement!;
          const current = vertical ? pane.clientWidth : pane.clientHeight;
          layout.resize(panel, clamp(current + (e.key === grow ? 16 : -16), pane));
        }}
      />
    </div>
  );
}
