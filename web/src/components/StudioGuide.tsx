import { useEffect, useRef } from "react";
import { Keyboard, X } from "lucide-react";

type Row = readonly [keys: readonly string[], action: string];
const sections: readonly (readonly [string, readonly Row[]])[] = [
  ["Tools · number row", [
    [["1"], "Select · drag a range, click lyrics, drag edges (2 also selects)"],
    [["3"], "Knife · click a syllable to split it, drag through it to leave a rest"],
    [["5"], "Erase · click an annotation to delete it, or a lyric to leave silence"],
    [["8"], "Draw · drag to add the pass technique"],
    [["F9", "F10"], "Previous / next tool · Esc returns to Select"],
  ]],
  ["Passes", [
    [["↑", "↓"], "Change pass: Lyrics & timing first, then one technique at a time"],
    [["S"], "Solo · show only the current pass on the timeline and in the lists"],
    [["N", "B"], "Next / previous syllable (lyrics pass) or mark (technique pass), played as you land"],
    [["Ctrl", "Enter"], "Finish the pass · ticks the technique reviewed and starts the next one"],
  ]],
  ["Lyrics pass", [
    [["Enter"], "Edit the selected syllable · F2 or double-click works too"],
    [["Tab"], "Apply the edit and move to the next syllable · Esc cancels"],
    [["Del"], "Delete the selected syllable or word and leave silence"],
    [["Drag edge"], "Retime a syllable boundary · shared edges move both neighbours"],
    [["Alt", "X"], "Split the syllable at the playhead · with the knife, Enter does the same"],
    [["Drag gap"], "Type new lyrics into empty time · double-click a gap to fill it"],
  ]],
  ["Technique pass", [
    [["I", "O"], "Punch in and out while listening · O adds the pass technique"],
    [["Enter"], "Add the pass technique to the selected range or lyrics"],
    [["Click lyric"], "Select a word (upper row) or syllable (lower row) · Shift extends, Ctrl/⌘ toggles"],
    [["Alt", "← →"], "Step through lyric intervals · add Shift to extend"],
    [["F2"], "Edit the selected annotation’s timing"],
    [["Del"], "Delete the selected annotation"],
  ]],
  ["Review suggestions", [
    [["Enter"], "Accept and move to the next suggestion"],
    [["Del"], "Reject and move to the next suggestion"],
    [["Shift", "A"], "Accept every suggestion in the list"],
  ]],
  ["Play & navigate", [
    [["Space"], "Play or stop · with a selection, plays exactly that range · Shift+Space plays on from the playhead"],
    [["P"], "Play the selection or annotation with 0.3 s either side"],
    [["L", "/"], "Loop (cycle) the selection"],
    [["← →"], "Seek 1 s · with Shift, 100 ms · Home / End jump to the ends"],
    [["Num Enter", "Num 0"], "Play / stop · Num . returns to the start, Num + − seek"],
    [["F"], "Follow playback (auto-scroll)"],
    [["G", "H"], "Zoom out / in · Shift+F fits the whole clip · Shift+Z zooms to the selection"],
    [["Wheel"], "Scroll pitch · over lanes, page through techniques · Shift pans, Ctrl zooms"],
    [["Ctrl", "Z"], "Undo · Ctrl+Y or Ctrl+Shift+Z redoes · Ctrl+S saves now"],
  ]],
];

export function StudioGuide({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog
      ref={dialog}
      className="sheet studio-guide"
      aria-labelledby="guide-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <header className="sheet-head">
        <Keyboard size={18} />
        <h2 id="guide-title">Shortcuts and gestures</h2>
        <button className="icon" aria-label="Close" onClick={onClose}>
          <X size={16} />
        </button>
      </header>
      <div className="guide-body">
        {sections.map(([title, rows]) => (
          <section key={title}>
            <h3>{title}</h3>
            <dl>
              {rows.map(([keys, action]) => (
                <div key={keys.join("+") + action}>
                  <dt>
                    {keys.map((k) => (
                      <kbd key={k}>{k}</kbd>
                    ))}
                  </dt>
                  <dd>{action}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
        <p className="guide-note">
          Keys follow Cubase where the two overlap. Alt-drag or middle-drag pans with any tool. Pinch to zoom, or drag the
          overview strip under the timeline to move around. Double-click the pitch scale to fit the sung range again.
        </p>
      </div>
    </dialog>
  );
}
