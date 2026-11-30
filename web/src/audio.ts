import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export interface Player {
  ready: boolean;
  playing: boolean;
  duration: number;
  rate: number;
  preservePitch: boolean;
  loop: [number, number] | null;
  peaks: Float32Array | null; // interleaved min/max per 10 ms frame
  time: () => number;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  seek: (t: number) => void;
  setRate: (r: number) => void;
  setPreservePitch: (b: boolean) => void;
  setLoop: (l: [number, number] | null) => void;
  playRange: (a: number, b: number) => void;
}

const PEAK_RATE = 100;

function computePeaks(buf: AudioBuffer): Float32Array {
  const ch = buf.numberOfChannels;
  const n = buf.length;
  const hop = Math.max(1, Math.round(buf.sampleRate / PEAK_RATE));
  const frames = Math.ceil(n / hop);
  const out = new Float32Array(frames * 2);
  const data = Array.from({ length: ch }, (_, i) => buf.getChannelData(i));
  for (let f = 0; f < frames; f++) {
    let mn = 1;
    let mx = -1;
    const a = f * hop;
    const b = Math.min(n, a + hop);
    for (let i = a; i < b; i++) {
      let v = 0;
      for (let c = 0; c < ch; c++) v += data[c][i];
      v /= ch;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    out[2 * f] = mn;
    out[2 * f + 1] = mx;
  }
  return out;
}

/** Short fades keep a cut through a waveform from clicking without moving its edges. */
const EDGE_FADE = 0.002;

interface BufferPlay {
  src: AudioBufferSourceNode;
  t0: number; // context time when the source started
  offset: number; // buffer position at t0
  start: number;
  end: number;
  rate: number;
  loop: boolean;
  returnTo: number;
}

/**
 * Plays through an HTMLAudioElement (pitch-preserving slow-down) and, once the clip is
 * decoded, plays ranges and loops from the AudioBuffer so they start and stop on the
 * exact sample instead of at the next animation frame.
 */
export function usePlayer(url: string | null): Player {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [ready, setReady] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [rate, setRateState] = useState(1);
  const [preservePitch, setPP] = useState(true);
  const [loop, setLoopState] = useState<[number, number] | null>(null);
  const [peaks, setPeaks] = useState<Float32Array | null>(null);
  const loopRef = useRef<[number, number] | null>(null);
  const stopAtRef = useRef<{ end: number; returnTo: number } | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const bufferRef = useRef<AudioBuffer | null>(null);
  const bufferPlay = useRef<BufferPlay | null>(null);
  const rateRef = useRef(1);
  const pitchRef = useRef(true);

  // Position of a buffer play, less the output latency, so the playhead matches what is heard.
  const bufferTime = useCallback((b: BufferPlay) => {
    const ctx = ctxRef.current;
    if (!ctx) return b.offset;
    const lag = (ctx.outputLatency || 0) + (ctx.baseLatency || 0);
    const moved = Math.max(0, ctx.currentTime - b.t0 - lag) * b.rate;
    if (!b.loop) return Math.min(b.end, b.offset + moved);
    return b.start + ((b.offset - b.start + moved) % (b.end - b.start));
  }, []);
  const stopBuffer = useCallback(() => {
    const b = bufferPlay.current;
    if (!b) return null;
    const at = bufferTime(b);
    bufferPlay.current = null;
    b.src.onended = null;
    try {
      b.src.stop();
    } catch {
      // already stopped
    }
    b.src.disconnect();
    return { at, returnTo: b.returnTo };
  }, [bufferTime]);
  // Exact playback needs the decoded clip, and Web Audio can't slow down without lowering the pitch.
  const canPlayExactly = () =>
    !!bufferRef.current && !!ctxRef.current && (rateRef.current === 1 || !pitchRef.current);
  const startBuffer = useCallback((start: number, end: number, looped: boolean, from = start) => {
    const ctx = ctxRef.current;
    const buffer = bufferRef.current;
    const a = audioRef.current;
    if (!ctx || !buffer || !a) return;
    stopBuffer();
    stopAtRef.current = null;
    if (!a.paused) a.pause();
    void ctx.resume();
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = rateRef.current;
    const t0 = ctx.currentTime;
    if (looped) {
      src.loop = true;
      src.loopStart = start;
      src.loopEnd = end;
      src.connect(ctx.destination);
      src.start(t0, from);
    } else {
      const wall = (end - start) / rateRef.current;
      const fade = Math.min(EDGE_FADE, wall / 4);
      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0, t0);
      gain.gain.linearRampToValueAtTime(1, t0 + fade);
      gain.gain.setValueAtTime(1, t0 + wall - fade);
      gain.gain.linearRampToValueAtTime(0, t0 + wall);
      src.connect(gain).connect(ctx.destination);
      src.start(t0, start, end - start);
    }
    const play: BufferPlay = { src, t0, offset: from, start, end, rate: rateRef.current, loop: looped, returnTo: start };
    src.onended = () => {
      if (bufferPlay.current !== play) return;
      bufferPlay.current = null;
      src.disconnect();
      a.currentTime = play.returnTo;
      setPlaying(false);
    };
    bufferPlay.current = play;
    a.currentTime = from;
    setPlaying(true);
  }, [stopBuffer]);

  useEffect(() => {
    setReady(false);
    setPeaks(null);
    setDuration(0);
    loopRef.current = null;
    stopAtRef.current = null;
    bufferRef.current = null;
    setLoopState(null);
    setPlaying(false);
    if (!url) return;
    let cancelled = false;
    let objectUrl: string | null = null;
    const audio = new Audio();
    audio.preload = "auto";
    audioRef.current = audio;
    const ctx = new AudioContext({ latencyHint: "interactive" });
    ctxRef.current = ctx;
    (async () => {
      const res = await fetch(url);
      const buf = await res.arrayBuffer();
      if (cancelled) return;
      if (!res.ok) throw new Error("Audio unavailable");
      objectUrl = URL.createObjectURL(new Blob([buf], { type: res.headers.get("content-type") || "audio/wav" }));
      audio.src = objectUrl;
      audio.onloadedmetadata = () => {
        if (cancelled) return;
        setDuration(audio.duration);
        setReady(true);
      };
      // The element pauses whenever a buffer play takes over; that still counts as playing.
      audio.onplay = () => setPlaying(true);
      audio.onpause = () => setPlaying(!!bufferPlay.current);
      audio.onended = () => setPlaying(!!bufferPlay.current);
      try {
        const decoded = await ctx.decodeAudioData(buf.slice(0));
        if (cancelled) return;
        bufferRef.current = decoded;
        setPeaks(computePeaks(decoded));
      } catch (e) {
        console.warn("waveform decode failed", e);
      }
    })().catch((e) => console.warn("Audio loading failed", e));
    return () => {
      cancelled = true;
      stopBuffer();
      audio.pause();
      audio.src = "";
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      audioRef.current = null;
      bufferRef.current = null;
      ctxRef.current = null;
      void ctx.close();
    };
  }, [url, stopBuffer]);

  // Loop and stop-at handling for element playback, the fallback when exact playback isn't possible.
  useEffect(() => {
    let raf = 0;
    const tick = () => {
      const a = audioRef.current;
      if (a && !a.paused) {
        const l = loopRef.current;
        const stopAt = stopAtRef.current;
        if (stopAt !== null && a.currentTime >= stopAt.end) {
          a.pause();
          a.currentTime = stopAt.returnTo;
          stopAtRef.current = null;
        } else if (stopAt === null && l && a.currentTime >= l[1]) a.currentTime = l[0];
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  const time = useCallback(() => {
    const b = bufferPlay.current;
    return b ? bufferTime(b) : audioRef.current?.currentTime ?? 0;
  }, [bufferTime]);
  const play = useCallback(() => {
    const a = audioRef.current;
    if (!a) return;
    const stopped = stopBuffer();
    if (stopped) a.currentTime = stopped.at;
    stopAtRef.current = null;
    const l = loopRef.current;
    if (l && (a.currentTime < l[0] || a.currentTime >= l[1])) a.currentTime = l[0];
    if (l && canPlayExactly()) startBuffer(l[0], l[1], true, a.currentTime);
    else void a.play();
  }, [stopBuffer, startBuffer]);
  // Stopping a range returns to where it started, like a DAW's "return to start position on stop".
  const pause = useCallback(() => {
    const a = audioRef.current;
    const stopped = stopBuffer();
    if (a && stopped) a.currentTime = stopped.returnTo;
    const stopAt = stopAtRef.current;
    stopAtRef.current = null;
    if (a && !a.paused) {
      a.pause();
      if (stopAt) a.currentTime = stopAt.returnTo;
    }
    setPlaying(false);
  }, [stopBuffer]);
  const toggle = useCallback(() => {
    const a = audioRef.current;
    if (!a) return;
    if (bufferPlay.current || !a.paused) pause();
    else play();
  }, [play, pause]);
  const seek = useCallback((t: number) => {
    const a = audioRef.current;
    if (!a) return;
    const stopped = stopBuffer();
    stopAtRef.current = null;
    a.currentTime = Math.max(0, Math.min(t, a.duration || t));
    if (stopped) setPlaying(false);
  }, [stopBuffer]);
  const setRate = useCallback((r: number) => {
    setRateState(r);
    rateRef.current = r;
    if (audioRef.current) audioRef.current.playbackRate = r;
  }, []);
  const setPreservePitch = useCallback((b: boolean) => {
    setPP(b);
    pitchRef.current = b;
    if (audioRef.current) audioRef.current.preservesPitch = b;
  }, []);
  const setLoop = useCallback((l: [number, number] | null) => {
    const range = l && l[1] > l[0] ? l : null;
    loopRef.current = range;
    setLoopState(range);
    const a = audioRef.current;
    if (!a) return;
    const inside = (t: number) => (range && t >= range[0] && t < range[1] ? t : range?.[0] ?? t);
    if (bufferPlay.current?.loop) {
      // Restart a running loop on the new range, or hand playback back to the element.
      const stopped = stopBuffer()!;
      a.currentTime = stopped.at;
      if (range) startBuffer(range[0], range[1], true, inside(stopped.at));
      else void a.play();
    } else if (range && !a.paused && !stopAtRef.current && canPlayExactly()) {
      startBuffer(range[0], range[1], true, inside(a.currentTime));
    }
  }, [stopBuffer, startBuffer]);
  const playRange = useCallback((start: number, end: number) => {
    const a = audioRef.current;
    if (!a) return;
    const total = bufferRef.current?.duration || a.duration || end;
    start = Math.max(0, start);
    end = Math.min(end, total);
    if (end <= start) return;
    if (canPlayExactly()) return startBuffer(start, end, false);
    stopBuffer();
    a.currentTime = start;
    stopAtRef.current = { end, returnTo: start };
    void a.play();
  }, [stopBuffer, startBuffer]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = rate;
      audioRef.current.preservesPitch = preservePitch;
    }
  }, [ready, rate, preservePitch]);

  return useMemo(
    () => ({ ready, playing, duration, rate, preservePitch, loop, peaks, time, play, pause, toggle, seek, setRate, setPreservePitch, setLoop, playRange }),
    [ready, playing, duration, rate, preservePitch, loop, peaks, time, play, pause, toggle, seek, setRate, setPreservePitch, setLoop, playRange],
  );
}

/** Space and the Play button: stop if playing, else play exactly the selection (or the loop, or on from the playhead). */
export function playPause(player: Player, range: [number, number] | null, ignoreRange = false) {
  if (player.playing) player.pause();
  else if (range && !ignoreRange && !player.loop) player.playRange(range[0], range[1]);
  else player.play();
}

/** P: the range with a little audio either side, to judge its edges in context. */
export const CONTEXT = 0.3;
export function playWithContext(player: Player, range: [number, number]) {
  player.playRange(Math.max(0, range[0] - CONTEXT), range[1] + CONTEXT);
}
