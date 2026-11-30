import { useEffect, useRef } from "react";
export function Overview({
  peaks,
  duration,
  view,
  onNavigate,
}: {
  peaks: Float32Array | null;
  duration: number;
  view: () => [number, number];
  onNavigate: (t: number) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const viewport = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = canvas.current!;
    const paint = () => {
      const w = el.clientWidth;
      if (!w) return;
      el.width = w;
      el.height = 28;
      const ctx = el.getContext("2d")!;
      ctx.fillStyle = "#597b78";
      if (!peaks) return;
      const n = peaks.length / 2;
      for (let x = 0; x < w; x++) {
        let max = 0;
        for (let f = Math.floor((x * n) / w); f < Math.min(n, Math.ceil(((x + 1) * n) / w)); f++)
          max = Math.max(max, Math.abs(peaks[f * 2]), peaks[f * 2 + 1]);
        ctx.fillRect(x, 14 - max * 13, 1, Math.max(1, 26 * max));
      }
    };
    const ro = new ResizeObserver(paint);
    ro.observe(el);
    paint();
    return () => ro.disconnect();
  }, [peaks]);
  useEffect(() => {
    let raf = 0;
    function frame() {
      const [a, b] = view();
      if (duration && viewport.current) {
        viewport.current.style.left = Math.min(100, (100 * a) / duration) + "%";
        viewport.current.style.width = Math.min(100, (100 * (b - a)) / duration) + "%";
      }
      raf = requestAnimationFrame(frame);
    }
    frame();
    return () => cancelAnimationFrame(raf);
  }, [view, duration]);
  function navigate(e: React.PointerEvent) {
    const box = e.currentTarget.getBoundingClientRect();
    onNavigate(((e.clientX - box.left) / box.width) * duration);
  }
  return (
    <div
      className="overview"
      tabIndex={0}
      aria-label="Recording overview"
      title="Drag to navigate the recording"
      onKeyDown={(e) => {
        if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
          e.preventDefault();
          e.stopPropagation();
          const [a, b] = view();
          onNavigate(e.key === "ArrowLeft" ? a : b);
        }
      }}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        navigate(e);
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) navigate(e);
      }}
    >
      <canvas ref={canvas} />
      <span ref={viewport} />
    </div>
  );
}
