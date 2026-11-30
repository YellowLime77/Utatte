import type { AnalysisData, LabelDef, Region } from "../types";

export interface Overlay {
  region: Region;
  label: LabelDef;
  suggestion: boolean;
  pitchLane?: number;
}

export function layerContours(marks: Overlay[]) {
  const ends: number[] = [];
  for (const mark of marks.sort((a, b) => a.region.start - b.region.start)) {
    if (mark.label.category !== "pitch") continue;
    let lane = ends.findIndex((t) => t <= mark.region.start);
    if (lane < 0) lane = ends.length;
    ends[lane] = mark.region.end;
    mark.pitchLane = lane;
  }
  return marks.sort((a, b) => (b.pitchLane ?? 0) - (a.pitchLane ?? 0));
}

export function drawOverlays(
  ctx: CanvasRenderingContext2D,
  marks: Overlay[],
  analysis: AnalysisData | null,
  t0: number,
  t1: number,
  x: (t: number) => number,
  y: (m: number) => number,
  top: number,
  height: number,
  selected: string | null,
) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x(t0), top, x(t1) - x(t0), height);
  ctx.clip();
  const visible = marks.filter(({ region: r }) => r.end > r.start && r.end >= t0 && r.start <= t1);
  for (const { region: r, label, suggestion } of visible) {
    if (label.category !== "timbre") continue;
    const left = x(r.start),
      w = Math.max(1, x(r.end) - left);
    ctx.fillStyle = label.color;
    ctx.globalAlpha = suggestion ? 0.07 : 0.13;
    ctx.fillRect(left, top, w, height);
    ctx.globalAlpha = suggestion ? 0.55 : 0.85;
    ctx.fillRect(left, top + height - 3, w, 2);
    ctx.fillRect(left, top + height - 8, 1, 7);
    ctx.fillRect(left + w - 1, top + height - 8, 1, 7);
  }
  ctx.globalAlpha = 1;
  let lastCaptionEnd = -Infinity;
  if (analysis)
    for (const { region: r, label, suggestion, pitchLane = 0 } of visible) {
      if (label.category !== "pitch") continue;
      const anchor = label.anchor;
      const fr = analysis.frame_rate;
      const first = Math.max(0, Math.ceil(Math.max(r.start, t0) * fr)),
        last = Math.min(analysis.midi.length - 1, Math.floor(Math.min(r.end, t1) * fr));
      ctx.lineWidth = (r.id === selected ? 4.5 : 3.2) + Math.min(4, pitchLane) * 3;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.setLineDash(suggestion ? [4, 3] : []);
      ctx.strokeStyle = label.color;
      ctx.fillStyle = label.color;
      ctx.beginPath();
      let pen = false,
        ax: number | null = null,
        ay = 0;
      for (let f = first; f <= last; f++) {
        const m = analysis.midi[f];
        if (m == null) {
          pen = false;
          continue;
        }
        const px = x(f / fr),
          py = y(m);
        if (pen) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
        pen = true;
        if (ax === null || anchor === "end") {
          ax = px;
          ay = py;
        }
      }
      ctx.stroke();
      if (ax !== null) {
        ctx.beginPath();
        if (anchor === "start" || anchor === "end") {
          const dir = anchor === "start" ? 1 : -1;
          ctx.moveTo(ax, ay);
          ctx.lineTo(ax - dir * 6, ay - 5);
          ctx.lineTo(ax - dir * 6, ay + 5);
          ctx.closePath();
        } else ctx.arc(ax, ay, 2, 0, 2 * Math.PI);
        ctx.fill();
        const left = Math.max(x(t0), x(r.start)) + 4;
        const available = Math.min(x(t1), x(r.end)) - left;
        const name = label.name.split(" (")[0];
        ctx.font = "600 10px system-ui,sans-serif";
        const captionWidth = ctx.measureText(name).width + 12;
        if (available > captionWidth + 8 && left > lastCaptionEnd + 4) {
          const captionTop = Math.max(top + 2, Math.min(top + height - 18, ay - 23));
          ctx.fillStyle = "#141a22";
          ctx.fillRect(left, captionTop, captionWidth, 15);
          ctx.fillStyle = label.color;
          ctx.fillRect(left, captionTop, 2, 15);
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(name, left + 6, captionTop + 7.5);
          lastCaptionEnd = left + captionWidth;
        }
      }
    }
  ctx.restore();
}
