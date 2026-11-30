# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primarily the author, an expert annotator of singing technique, working alone at a desktop or laptop with mouse and keyboard. Speed, keyboard flow and dense information matter more than first-run guidance. Other devices on the tailnet can open the app, but desktop (1280px and wider) is the design target; smaller screens must stay usable.

## Product Purpose

Utatte (歌って) annotates singing techniques on vocal recordings, trains a detector on those annotations, and shows detected techniques on the lyrics of any vocal track. Success: annotating a clip, reviewing suggestions and reading an analysis all happen without hunting for controls.

## Operating Context

One local web app with three workspaces:

- **Studio**: projects of clips; per clip a timeline (spectrogram, pitch contour, notes, waveform, aligned lyrics, technique lanes), a technique palette, an annotation/suggestion/lyrics list and an inspector. Hotkeys, slowed pitch-preserving playback, loops, undo/redo, autosave, rule/model suggestions to accept or reject, lyric alignment and in-track lyric editing (knife, readings).
- **Analyzer**: upload a vocal track (+ lyrics), get a lyric sheet with a symbol per technique, karaoke highlighting synced to playback, and the same timeline. Sensitivity, exports, reading corrections, re-runs, and sending a result to the Studio for correction. Studio clips can also be viewed here.
- **Models**: train detectors on projects, compare per-label metrics, choose the default.

## Capabilities and Constraints

- React 19 + Vite + TypeScript front end in `web/`, served by a FastAPI backend (`utatte/server`). Icons: lucide-react.
- Japanese (kana/kanji, furigana-style readings), English (syllable dots) and Mandarin (pinyin) lyrics.
- Technique labels are per project and user-editable (name, Japanese name, symbol, colour, layer, placement, shortcut).
- Timeline rendering is a canvas engine (`web/src/timeline`); the surrounding UI is DOM.

## Brand Commitments

- Name: Utatte · 歌って. Dark charcoal interface with a mint accent; keep this identity (confirmed 2026-11-26).
- Studio layout is fixed with collapsible, resizable panels rather than free docking (confirmed 2026-11-26).

## Product Principles

1. The timeline is the work surface; chrome around it stays thin and predictable.
2. Every action has a visible control and a shortcut; the visible control teaches the shortcut.
3. The current mode and selection are always legible: what is selected, what a key press will do.
4. Reading an analysis needs no prior knowledge: symbols always have a visible legend.
5. Density over decoration; motion only to convey state.
