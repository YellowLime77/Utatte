import { useEffect, useState, type ReactNode } from "react";
import { Focus, Minus, Pause, Play, Plus, Repeat2, SkipBack, ScanLine, ScanSearch } from "lucide-react";
import { playPause, playWithContext, type Player } from "../audio";
import { timecode } from "../notation";

const RATES = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2];

export function Transport({
  player,
  selection,
  onZoom,
  onFit,
  onFitSelection,
  children,
}: {
  player: Player;
  selection: [number, number] | null;
  onZoom?: (f: number) => void;
  onFit?: () => void;
  onFitSelection?: () => void;
  children?: ReactNode;
}) {
  const [now, setNow] = useState(0);
  useEffect(() => {
    let id = 0;
    const tick = () => {
      setNow(Math.floor(player.time() * 50) / 50);
      id = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(id);
  }, [player.time]);
  return (
    <div className="transport" role="toolbar" aria-label="Playback">
      <div className="transport-buttons">
        <button
          className="icon"
          aria-label="Return to start"
          title="Return to start (Home)"
          disabled={!player.ready}
          onClick={() => player.seek(0)}
        >
          <SkipBack size={16} />
        </button>
        <button
          className="play"
          aria-label={player.playing ? "Stop" : selection && !player.loop ? "Play the selection" : "Play"}
          title={player.playing ? "Stop (Space)" : selection && !player.loop ? "Play exactly the selection (Space) · Shift+Space plays on from the playhead" : "Play (Space)"}
          disabled={!player.ready}
          onClick={(e) => playPause(player, selection, e.shiftKey)}
        >
          {player.playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
        </button>
        <button
          className="icon"
          aria-label="Play the selection with context"
          disabled={!selection || !player.ready}
          title="Play the selection with 0.3 s either side (P)"
          onClick={() => selection && playWithContext(player, selection)}
        >
          <ScanLine size={16} />
        </button>
        <button
          className={player.loop ? "icon chosen" : "icon"}
          aria-label="Loop selection"
          aria-pressed={!!player.loop}
          title={player.loop ? "Stop looping (L)" : "Loop selection (L or /)"}
          disabled={!selection && !player.loop}
          onClick={() => player.setLoop(player.loop ? null : selection)}
        >
          <Repeat2 size={16} />
        </button>
      </div>
      <div className="clock" aria-label="Playback position">
        <strong>{timecode(now)}</strong>
        <span>{timecode(player.duration)}</span>
      </div>
      <div className="rate">
        <select
          aria-label="Playback speed"
          title="Playback speed"
          value={player.rate}
          onChange={(e) => player.setRate(+e.target.value)}
        >
          {RATES.map((r) => (
            <option key={r} value={r}>
              {r}×
            </option>
          ))}
        </select>
        <label className="check keep-pitch" title="Keep the original pitch when slowed down or sped up">
          <input
            type="checkbox"
            checked={player.preservePitch}
            onChange={(e) => player.setPreservePitch(e.target.checked)}
          />
          Keep pitch
        </label>
      </div>
      <span className="grow" />
      {children}
      {onZoom && (
        <div className="zoom segmented" role="group" aria-label="Zoom">
          <button aria-label="Zoom out" title="Zoom out (G)" onClick={() => onZoom(1 / 1.5)}>
            <Minus size={15} />
          </button>
          <button aria-label="Zoom in" title="Zoom in (H)" onClick={() => onZoom(1.5)}>
            <Plus size={15} />
          </button>
          <button title="Fit the whole recording (Shift+F)" onClick={onFit}>
            <Focus size={15} /> <span>Fit</span>
          </button>
          {onFitSelection && (
            <button
              aria-label="Zoom to selection"
              title="Zoom to selection (Shift+Z)"
              disabled={!selection}
              onClick={onFitSelection}
            >
              <ScanSearch size={15} />
              <span>Selection</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}
