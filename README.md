<p align="center">
  <img src=".github/readme/turtle.png" width="148" alt="">
</p>

<h1 align="center"><ruby>歌<rp>(</rp><rt>うた</rt><rp>)</rp></ruby>って · utatte</h1>

<p align="center">
  <i>godan verb, te-form of <a href="https://jisho.org/search/%E6%AD%8C%E3%81%A3%E3%81%A6">歌う</a></i><br>
  <b>1.</b> to sing&ensp; <b>2.</b> to sing of (love, beauty, etc.) in a poem
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-86e3c3?logo=python&logoColor=white&labelColor=11151b">
  <img alt="PyTorch with CUDA" src="https://img.shields.io/badge/pytorch-CUDA-86e3c3?logo=pytorch&logoColor=white&labelColor=11151b">
  <img alt="React 19" src="https://img.shields.io/badge/react-19-86e3c3?logo=react&logoColor=white&labelColor=11151b">
  <img alt="FastAPI" src="https://img.shields.io/badge/fastapi-local_server-86e3c3?logo=fastapi&logoColor=white&labelColor=11151b">
  <img alt="Lyrics in Japanese, English and Mandarin" src="https://img.shields.io/badge/lyrics-ja_%C2%B7_en_%C2%B7_zh-86e3c3?labelColor=11151b">
</p>

<p align="center">
  <img src=".github/readme/demo.gif" alt="The Studio playing ten seconds of an annotated vocal: a pitch line over the spectrogram, with one lane each for vibrato, fall, bend up, slide, hiccup, falsetto, breath and belt underneath. Clicking the belt mark opens it in the inspector with its start, end and length.">
</p>

<p align="center"><sub>
  <a href="#quick-start-windows">quick start</a> ·
  <a href="#studio">studio</a> ·
  <a href="#lyrics-and-readings">lyrics</a> ·
  <a href="#typical-workflow">workflow</a> ·
  <a href="#how-the-detector-works">the detector</a> ·
  <a href="#measured-results">results</a> ·
  <a href="#command-line">cli</a> ·
  <a href="#licences">licences</a>
</sub></p>

Utatte is about singing technique: the scoop up into a note (shakuri), the small turn inside one (kobushi), vibrato, slides, breaths, falsetto, vocal fry, etc.. You mark them by ear in the Studio and train a detector on what you marked. The Analyzer then finds them in other vocal tracks and puts a symbol for each one on the lyrics. Rule-based detectors cover the pitch ornaments before you've marked anything.

It runs as one local web app (`http://127.0.0.1:8750`) with three workspaces:

| Workspace | What you do there |
| --- | --- |
| **Studio** | Annotate a clip one listening pass at a time: lyrics first, then one pass per technique. Spectrogram, pitch contour, detected notes, waveform and aligned lyrics share one timeline, with a lane per technique. Cubase-style keys, slowed playback that keeps pitch, loops, undo/redo, autosave, and suggestions from the rules or a model to accept or reject. |
| **Models** | Train the frame-level, multi-label detector (spectrogram CNN + pitch and voice-quality descriptors + MERT + Conformer). It is tuned on held-out singers or songs and scored once on a separate test set. Also from the command line: `utatte train`, `utatte analyze`. |
| **Analyzer** | Give it a vocal track and, optionally, its lyrics. You get the lyrics with a symbol on each technique, karaoke highlighting synced to playback, and the timeline with pitch, spectrogram and technique lanes. Export, adjust sensitivity, or send the result to the Studio to correct it. |

## Quick start (Windows)

```bat
start.bat
```

First run creates `.venv`, installs PyTorch (CUDA 13.2 wheels) and the package, builds the UI, then opens the browser. Manual equivalent:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install -e .[dev]
cd web && npm install && npm run build && cd ..
.venv\Scripts\python -m utatte.cli serve          :: picks the next free port if 8750 is busy
```

Models are downloaded from Hugging Face on first use: RMVPE pitch tracker (180 MB), MMS forced aligner (1.2 GB), Qwen3-ForcedAligner-0.6B (1.8 GB), MERT-v1-95M (380 MB). The aligner fine-tuned on singing is trained locally. Import GTSinger (see below), then run `utatte train-aligner --project <its project id>`. It takes about 10 minutes and 600 MB on disk.

## Open from another device

`start.bat` starts the app on loopback and prints the address of the active Tailscale interface. Open that address and port on another device signed into the same tailnet. The equivalent CLI command is `utatte serve --tailnet`. For local-only use, run `utatte serve`.

For persistent forwarding on port 8750, run `tailscale serve --bg --tcp=8750 tcp://127.0.0.1:8750`. Open `http://<Tailscale-IP>:8750/` in a browser on the tailnet. This also works with the MagicDNS hostname. Utatte must be listening on local port 8750. Devices allowed to reach that port have the same editing access as the host.

## Studio

The studio opens the last clip on this device, or the most recently updated clip in the first available project. You work through a clip in passes, listening for one thing at a time. The first pass is **Lyrics & timing**: the sound and timing of each syllable. After that comes one pass per technique. The **Passes** panel on the left lists them, and **↑/↓** changes pass. **Solo** (`S`) shows only the current pass on the timeline and in the lists. **Finish pass** (`Ctrl+Enter`) ticks the technique as reviewed for the clip and moves on to the next unreviewed one.

Keys follow Cubase where the two overlap. The number row picks the tool: `1` Select, `3` Knife, `5` Erase and `8` Draw. `F9`/`F10` step through the tools and `Esc` returns to Select. Press `?` in the Studio for every shortcut and gesture.

### Lyrics pass

In **Select**, click the upper lyric row for a word or the lower row for a syllable. **N**/**B** step through the syllables and play each one. **Enter**, **F2** or a double-click edits the selection. On the upper row you edit the written word. On the lower row you edit the sung syllable, in kana, romaji, pinyin (including numbered tones) or English spelling. **Enter** applies, **Tab** applies and moves to the next syllable, and **Esc** cancels. **Del** deletes the selected syllable or word and leaves silence.

Drag a syllable edge to retime it. Dragging a shared edge retimes both neighbours. For precise timing, open a word from the searchable **Lyrics** tab.

Drag across empty time in the lyrics track and type directly in the track. Double-click a gap between syllables to use its full duration. Press **Enter** to save or **Esc** to cancel. A new phrase shares the time evenly across its syllables. Inside an existing word, the text supplies the missing sung reading.

Choose **Knife** (`3`) and click a syllable where you want to split it. The guide lines up the cut with the waveform. Both pieces start with the same reading, and **F2** edits the selected right-hand piece. To leave a rest, drag across the part of a syllable that should be silent. **Enter** cuts at the playhead, **Shift+Enter** leaves a rest from there to the syllable end, and **Esc** returns to Select. **Alt+X** cuts at the playhead with any tool. Cuts, rests and gap entries support undo, redo and autosave.

### Technique passes

A technique pass adds only its own technique. There are four ways to mark one:

* With **Draw**, drag across the waveform or pitch view, or in an empty technique lane, to mark the audible duration of the technique. For a short fall, mark from the start of the pitch drop to its release.
* Press **I** and **O** while listening to punch in and out. **O** adds the technique straight away.
* With **Select**, drag a range or click lyric intervals (**Shift-click** extends, **Ctrl/⌘-click** toggles, **Alt+←/→** steps and **Alt+Shift+←/→** extends), then press **Enter**.
* With **Draw**, click a timed syllable to stamp the technique on it. Onset techniques take the start of the syllable and release techniques its end. Between-syllable techniques take the boundary on the side you click, and the rest the whole syllable.

**N**/**B** (or `]`/`[`) step to the next or previous mark and play it. **F2** edits the selected mark's timing in the inspector, and **Del** deletes it. Older annotations with a single timestamp appear as **Needs range**. Set their start or end in the inspector to include them in custom-model training.

Pitch techniques trace the measured contour. Timbre techniques shade their actual intervals. Dashed outlines indicate suggestions.

**New technique type** and **Edit technique types** in the Passes panel open the project's technique library. Each technique has a name, a Japanese name, a layer (pitch contour or timbre region), an icon (from icon families or a custom symbol), a color, where its symbol goes on the lyrics, a detector minimum duration and a description.

### Suggestions

The **Suggestions** tab runs **Detect** with the pitch rules or a trained model. **Enter** accepts the selected suggestion and **Del** rejects it, and either moves on to the next one. **Accept** and **Reject** apply to every suggestion shown after searching or hiding techniques (**Shift+A** accepts them). Suggestions show detector confidence when available and can be ordered by time or confidence. Search the **Annotations** and **Suggestions** lists by technique, aligned lyric or reading. Select a result to locate it on the timeline.

### Layout and navigation

The Passes panel sits on the left, the inspector on the right, and the annotations and lyrics list under the timeline. The toolbar buttons show or hide each panel. Drag a divider to resize a panel, or focus the divider and use the arrow keys. The browser remembers your layout, and **View → Reset panel layout** restores the default. **View** also holds the timeline layers and display settings. On narrow windows the side panels float over the timeline. The timeline stays in place while the panels scroll independently. When technique lanes fill the available space, the arrows below them page through the rest.

The inspector shows the selected annotation's timing, the clip's review status (which techniques are fully annotated, and an optional review range), and **Clip details** (singer, song and test set).

Studio and Analyzer use the same timeline gestures. Wheel up or down to scroll pitch. Over paged technique lanes, the wheel steps through lanes. **Shift+wheel** and horizontal trackpad swipes pan in time. **Ctrl+wheel** zooms time and **Ctrl+Shift+wheel** zooms pitch around the pointer. Command also works on Mac. Pinch to zoom time, double-click the pitch scale to restore the sung range, or drag the overview to navigate the recording. Alt-drag or middle-drag pans with any tool.

## Lyrics and readings

The Analyzer shows a recording as **Both**, **Lyric sheet** or **Timeline**. The views share selection and playback.

Choose **Lyric language** under **Source lyrics** in the Studio's **Lyrics** tab, or when creating an Analyzer recording. The lyric sheet shows each technique on its sung syllable. Japanese shows the kana reading with the written word above it. English uses dots between syllables, as in **beau·ti·ful**. You can set the breaks for a particular performance by entering a hyphenated reading such as `sing-ing`. For older English recordings, the sheet estimates syllable boundaries within each saved word interval. **Align to audio** refines those timings. Mandarin aligns one syllable per Han character and displays tone-marked pinyin. You can enter pinyin such as `hǎo` or `hao3`. The original text and word intervals survive reading edits. Japanese is the default for existing clips and sessions.

Utatte feeds each Japanese lyric line to Kashi-G2P. When its reading differs from UniDic, the forced aligner scores the alternatives against the singing. Kashi's reading starts ahead, except for a verb or adjective. There, UniDic's reading starts ahead, because the okurigana identify the word. In the bundled lyrics Kashi misread 17 of 19 such disagreements (進む as すさむ, 愛して as いとして). The first kanji analysis downloads a checksum-verified model bundle (about 104 MiB) into the user's cache. If the bundle is unavailable, UniDic supplies the readings. Imported GTSinger clips resolve compounds in phrase context while retaining the recorded word intervals. Older imports use this reading path when opened. Kana display uses WanaKana and preserves long-vowel marks and Latin text. [Kashi-G2P](https://github.com/Xiantaidu/kashi-g2p) · [WanaKana](https://github.com/WaniKani/WanaKana)

Singers often use readings the dictionary doesn't give. For words such as 私 (あたし), 本当 (ほんと), 明日 (あした/あす), 宇宙 (そら), 運命 (さだめ) or 本気 (マジ), **Align to audio** also tries the common sung and gikun readings (`LYRIC_READINGS` in `utatte/lyrics/japanese.py`). It also tries the other native readings UniDic lists for the same noun, such as 音 おと/ね and 夜 よる/よ. This applies only to a word that stands on its own in that line. In 理科室 or 心拍数, MeCab reads 室 and 数 as suffixes, so 室 むろ and 数 かず are never tried. Proper names, Sino-Japanese readings of a lone kanji (林 りん), compound-only voiced forms (心 ごころ) and entries for a different word are left out. It keeps an alternative only when the recording clearly favours it. Mandarin does the same for a few characters with sung variants, such as 的 dí and 谁 shéi. A reading chosen from the recording is underlined with dots on the lyric sheet and has an ear icon in the word lists. When a kana word in GTSinger lyrics was rewritten as its kanji (そら → 宇宙), alignment recovered the sung reading 56 times out of 60. On a hand-checked separated stem it found あたし for three of four 私.

A word that comes back in a song gets one reading for the whole song. The evidence from every occurrence is added up, so one clearly heard 的 dí makes the quieter ones dí as well. An occurrence that clearly sounds different still keeps its own reading. Where the acoustic model hears almost nothing, as in falsetto or behind a heavy filter effect, a word keeps the song's reading or its dictionary reading. Without this rule the shorter candidate always won there (この先 read せん).

Lyrics sometimes write part of a word in katakana for style, as in 夜ナ夜ナ. The tokenizer then reads the pieces on their own (よる・ナ・よる・ナ). Each line is therefore also analysed with its katakana read as hiragana. Where that finds one dictionary word, such as 夜な夜な, the word is read よナよナ, keeping the original script. The piecewise reading stays as an alternative for the recording to decide.

With **Find ad-libs** on (Lyrics tab, on by default), alignment also listens for sung syllables the text leaves out (あ, お, ん, oh, yeah, 啊…). It can add one at a word boundary where a new note starts, as long as it doesn't repeat the vowel before it. Added syllables appear in parentheses and never change the source text. Delete a wrong one like any syllable. The acoustic evidence for a short extra vowel is weak, so the setting is conservative: it found about a third of the syllables removed from GTSinger lyrics, and added about one unwanted syllable per ten clips. Turn it off before re-aligning a clip where you deleted false ones.

For Japanese, select a word in the studio’s **Lyrics** tab or the analyzer’s **Edit readings**, audition it, and enter hiragana or katakana. If the mora count changes, Utatte distributes the internal boundaries over the word’s interval. **Align to audio** refines those timings using the correction. The script selector switches between original text, hiragana and katakana.

## Typical workflow

1. **Studio → New project → Add recordings** (10–60 s excerpts of isolated vocals are quickest). Set singer and song, one singer per clip: held-out sets are split by singer (3+ singers) or song so scores reflect unseen material. Mark a fixed set of clips as **Test set** under *Clip details* (ideally every clip of one or two singers) so scores stay comparable as you add annotations.
2. In a clip, paste the lyrics under **Lyrics → Source lyrics** and choose **Align to audio**. In the **Lyrics & timing** pass, step through the syllables, fix readings and edges, then **Finish pass**.
3. Optionally pre-label: **Suggestions → Detect** with **Pitch rules** finds vibrato, shakuri, fall, bend, slide and kobushi candidates. A trained model suggests every technique it knows. Accept, adjust or reject each suggestion.
4. Work through the technique passes, listening for one technique at a time. Mark it, then **Finish pass**, which ticks it as reviewed for the clip.
5. Set the clip to **Done** once every technique is reviewed. Training only learns from reviewed techniques: an unticked one is left out of the loss rather than treated as absent. A **Done** clip counts every technique in the project as reviewed, including types added later. After adding a technique type, set your Done clips back to **In progress** until you have checked them for it.
6. **Models → Train**. Optionally warm-start from a model pretrained on GTSinger (see below).
7. Use the new model to **Detect** on unannotated clips and correct its mistakes (active learning), or in **Analyze**. From Analyze, **Correct in Studio** copies a song and its predictions into a project.

### Annotation shortcuts

| Group | Keys |
| --- | --- |
| Tools | `1` Select · `3` Knife · `5` Erase · `8` Draw · `F9`/`F10` previous/next tool · `Esc` back to Select |
| Passes | `↑`/`↓` change pass · `S` solo · `N`/`B` next/previous syllable or mark · `Ctrl+Enter` finish pass |
| Lyrics pass | `Enter` or `F2` edit · `Tab` apply and edit the next syllable · `Del` delete, leaving silence · `Alt+X` split at the playhead |
| Technique pass | `I`/`O` punch in/out (`O` adds the technique) · `Enter` add it to the selection · `Alt+←/→` step through lyric intervals · `F2` edit timing · `Del` delete |
| Suggestions | `Enter` accept · `Del` reject · `Shift+A` accept every suggestion shown |
| Playback | `Space` play/stop (a selection plays exactly that range; `Shift+Space` plays on) · `P` play with 0.3 s either side · `L` or `/` loop · `←`/`→` seek 1 s (`Shift` 100 ms) · `Home`/`End` · numpad Enter/0/./+/− transport · `F` follow playback |
| View and edit | `G`/`H` zoom out/in · `Shift+F` fit the clip · `Shift+Z` zoom to the selection · `Ctrl+Z`/`Ctrl+Y` undo/redo · `Ctrl+S` save now · `?` shortcut guide |

### Label set and conventions

Techniques belong to each project. Their names, symbols, colors, layers, lyric placement and minimum durations are editable. Existing types keep stable IDs. Defaults:

| Label | Symbol | Region to mark |
| --- | --- | --- |
| vibrato ビブラート | ∿ | from the first to the last regular oscillation (≈4–8 Hz) |
| shakuri しゃくり | ⤴ | from the low start of the scoop to arrival at the target pitch |
| fall フォール | ⤵ | from where the pitch leaves the note to where the voice stops |
| kobushi こぶし | 〽 | the ornamental turn/flick itself, not the whole note |
| bend up (end) 語尾上げ | ↑ | the rise at the end of a note |
| bend down (start) 上からの入り | ↓ | from the high start to arrival at the target |
| slide ポルタメント | ⌒ | the audible glide between two notes |
| hiccup ヒーカップ | ʔ | the flip/catch |
| falsetto, ganari, vocal fry, nasal, breathy | ᶠ ≋ ᵉ ⁿ ʰ | the whole stretch where the quality is present |
| breath ブレス | , | the audible inhale, usually in the gap between syllables |
| staccato スタッカート | • | from the end of the note through the glottal stop that cuts it off (not a release into a breath or a legato join) |

**Symbol on the lyrics** sets where a technique's symbol goes on the lyric sheet and in the text export:

* **Before the syllable** where it begins: shakuri, bend down, vocal fry.
* **After the syllable** where it ends: fall, bend up, staccato.
* **Between two syllables**: slide, breath. The symbol follows the syllable the glide or breath leaves, so a breath at the end of a line stays on that line.
* **Over the syllables it covers**, with a bar under each: vibrato, kobushi, hiccup and the other timbre states. A timbre state's symbol sits on the syllable where it begins.

Placement only changes how a technique is displayed. Training and detection use the marked time range.

Pitch ornaments are judged relative to the note being sung: a scoop is below *its* target, not just a rising line. Write down your own boundary conventions and keep them consistent; boundary consistency matters more than model choice. Training ignores ±20 ms around every boundary to tolerate small inconsistencies.

## How the detector works

The task is framed as polyphonic sound event detection: every 10 ms frame gets an independent probability per label, so techniques can overlap (falsetto + vibrato) and have any duration.

**Inputs, all on one 100 Hz grid**

* **Pitch:** RMVPE (robust vocal pitch estimator), cleaned for octave blips and short gaps. Note plateaus are segmented with a vibrato-insensitive trend, so ornaments can be measured relative to the note target.
* **Descriptor tracks** (`utatte/features.py`): absolute and singer-relative pitch, deviation from the current note, pitch velocity and acceleration, vibrato rate/extent/regularity, distance to note and phrase boundaries, the eight rule-detector cue tracks, voice quality (H1–H2, spectral tilt, harmonicity, subharmonic ratio, HF noise, flatness, loudness, centroid, plus cepstral peak prominence, H1 against the strongest 2–4.5 kHz harmonic, inter-harmonic noise at 1–4 kHz with F0-scaled windows, and 1–4 kHz envelope-modulation roughness) and lyric context (mora onsets, vowel identity, ん, nasal onsets). Lyric tracks are randomly dropped during training so the model also works without lyrics. Otherwise their mora times get simulated aligner error: each word moves by a few tens of ms, or by 200–600 ms for up to 24% of words, matching the aligner's measured error below. The error level is drawn per crop, from none up to the full measured error (`--lyric-jitter`). Without this, a model trained on exact lyric times starts and stops events on lyric boundaries, and aligned lyrics then make it worse than no lyrics (see Measured results). Inference runs on 12 s windows; the window is saved with each model, so its thresholds are always applied at the window they were tuned on.
* **Spectrogram branch:** multi-resolution log-mel (43/21/11 ms windows) stacked with a mel-band pitchgram. Conv blocks use instance normalisation and squeeze-and-excitation and pool over frequency only. These are the components that helped in PrimaDNN (Yamamoto et al., EUSIPCO 2023), the strongest published J-POP technique detector.
* **SSL branch:** a learned softmax-weighted sum of all 13 hidden layers of MERT-v1-95M (music self-supervised model, 75 Hz). It is loaded into transformers' native `HubertModel`: the checkpoint has no MERT-specific layers, so no `trust_remote_code` is needed. WavLM Base+ is selectable, or none.

**Model:** concatenated streams → 3 Conformer blocks (d = 192) → sigmoid heads for activity, onset and offset (onset/offset are auxiliary targets that sharpen boundaries).

**Training** (`utatte/model/train.py`): focal BCE with per-label positive weights; per-clip masks for unreviewed labels and review ranges; class-balanced crops centred on rare events; spectral-tilt EQ and noise augmentation (no pitch shifting or time stretching, which would alter vibrato rate and register cues); AdamW with cosine schedule; EMA weights. Three group-disjoint sets: training, a tuning set (best epoch and per-label thresholds) and a test set that is only scored once at the end, with 95% bootstrap intervals that resample singers (or songs). Clips marked **Test set** in Studio form the test set; otherwise one is held out automatically once there are 3+ singers or songs. With fewer, the Models page reports tuning-set scores and says they run high. The encoder is frozen by default (`--ssl-finetune-layers N` unfreezes the top layers).

**Decoding:** median smoothing, hysteresis thresholds (tuned per label on the tuning set), gap merging and minimum duration per label. With `--onset-split`, a region is also split where the onset head peaks inside it, giving back-to-back events. The split level is tuned per label on the tuning set and only switched on when it adds at least 3 points of event-F1 over 20+ events. It is off by default because on GTSinger it never improved event-F1 on unseen songs; try it if your labels have many back-to-back events, and keep it only if the test-set event-F1 rises. Pitch-category labels are restricted to voiced regions. Events are then attached to the morae they cover and written where their technique's **Symbol on the lyrics** setting puts them (see Label set and conventions).

**Rule detectors** (`utatte/rules.py`) need no training: vibrato from chains of regular extrema, shakuri/bends from the approach to each note's target, falls/end bends at phrase ends, slides from slow inter-note transitions, kobushi from short non-periodic excursions. They provide pre-labels, the no-model fallback (pitch labels only), and input features. If a trained model lacks a pitch label, the rules fill it in.

The MMS-300M multilingual CTC model aligns English syllables, Mandarin syllables and Japanese morae with a Viterbi pass. Mandarin uses contextual pinyin readings from pypinyin. Japanese readings account for particles such as は/へ/を, pronounced wa/e/o. A small bonus places vowels near note onsets. Every syllable lasts at least 60 ms. Without this limit, in a passage the acoustic model could not hear, several syllables landed on the same note onset, a frame or two apart. A syllable ends with its own voiced stretch, at the first pause of 200 ms or more, so a breath or leftover backing vocal later in a rest no longer stretches it across the rest. Qwen3-ForcedAligner-0.6B then times the same syllables independently, in passes of up to 30 s. Where its onset is within 100 ms of the CTC one, its onset is used, as long as it stays 60 ms from the neighbouring syllables. It is more precise than MMS, but it loses its place more often on singing (20% of GTSinger word onsets off by more than 0.5 s, against 14% for MMS), so it never overrides a large disagreement. If it can't load, alignment continues with MMS alone. `utatte bench-align` scores alignment against a project's checked lyric times.

Japanese lyrics are aligned with a copy of MMS fine-tuned on singing when one exists (`data/aligners/sung-ja`, made by `utatte train-aligner`). Without it, Utatte uses the stock MMS model. MMS was trained on read speech. In high, falsetto or band-limited passages of a separated stem it often hears nothing, and outputs only "blank" for whole lines. The syllables there were placed by guesswork. These were the lines that came out wrong. On one J-pop stem, a filter-effect verse, a falsetto line and the first chorus gave 0.002–0.05 non-blank probability per voiced frame, against about 0.1 elsewhere. After fine-tuning, every one of those passages was at 0.08–0.11. Training needs only clips and their lyrics, not syllable times. `train-aligner` trains the upper half of the network for two epochs on a project's sung clips and holds out about one song in five for testing. Reverb, band-pass and EQ effects, saturation, noise and a quiet second voice are mixed into the training audio, so the model also hears separated stems. On GTSinger's Japanese takes (4 h, 25 songs) this takes about 10 minutes on an 8 GB GPU. Clips over 30 s are cut at line breaks using their saved lyric times, so add your own stems only once you have checked their timing. `bench-align` scores a project the aligner was trained on only on its held-out songs (`--stock-aligner` compares with plain MMS). Mandarin and English use the stock model.

### Measured results

| Check | Result |
| --- | --- |
| Pitch on synthetic singing with known F0 | median error < 1 cent, 100% voicing recall |
| Rule detectors on synthetic ornaments (tests) | every planted shakuri, vibrato, fall, bend and kobushi found |
| Lyric alignment, 200 GTSinger clips (1,939 word onsets vs. annotated times) | MMS alone: median error 52 ms, 49% within 50 ms, 67% within 100 ms, 76% within 200 ms. MMS + Qwen3 refinement: median 35 ms, 56% within 50 ms, 68% within 100 ms, 76% within 200 ms. About 6% of the reference onsets are themselves wrong: both aligners agree on a different time. |
| Same, Qwen3-ForcedAligner alone | median 32 ms, 58% within 50 ms, 71% within 200 ms, 20% off by over 0.5 s |
| Ends of words followed by a rest of 0.2 s or more (GTSinger, two samples of 200 clips) | ending at the last pitched frame before the next word: 24-29% more than 150 ms late, 21-26% past half the rest. Ending at the first 200 ms pause: 10-13% late, 7-10% past half the rest; ending more than 150 ms early 4-5% either way |
| Hand-checked separated stem, 31 syllable onsets moved by hand | MMS alone: median 34 ms, 68% within 50 ms. With refinement: median 21 ms, 71% within 50 ms |
| Lyric alignment with refinement, 200 clips from the 11 GTSinger songs held out of the sung fine-tune (word onsets) | Stock MMS: median 40 ms, 56% within 50 ms, 67% within 100 ms. Sung fine-tune: 32 ms, 59%, 70%. With a 400–3000 Hz band-pass on the audio: 42 ms, 53%, 67% against 38 ms, 57%, 69%. With 1.8 s reverb: 50 ms, 50%, 66% against 42 ms, 54%, 70%. Off by over 0.5 s: 15–16% for both, mostly bad reference times (see above) |
| Same clips, CTC only (no refinement) | Stock: median 51 ms, 49% within 50 ms, 67% within 100 ms. Fine-tune: 48 ms, 53%, 70% |
| Hand-checked stem, 31 moved onsets, sung fine-tune with refinement | 77% within 50 ms and 100% within 100 ms, against 71% and 94% for stock MMS. Readings: 62 of 62 match the hand-checked ones, all four あたし included |
| Minimum syllable length of 60 ms (held-out GTSinger, either model) | Word onsets within ±0.5 points. Syllables under 60 ms fell from 2% to 0.7%. On a 4-minute J-pop stem with stock MMS, from 35 to 3 |
| GTSinger Japanese, held-out songs (377 clips, 4,551 s), MERT model | segment macro-F1 **0.764** (falsetto 0.973, breathy 0.986, vibrato 0.655, slide 0.442); event macro-F1 0.587; mean AP **0.746** |
| Same data, no SSL encoder (spectrogram + descriptors only) | segment macro-F1 0.772 (vibrato 0.642, slide 0.506); event macro-F1 0.609; mean AP 0.727 |
| Rule vibrato detector vs. GTSinger vibrato labels | segment F1 0.33 |
| Single voice-quality tracks, breathy vs. plain GTSinger takes (frame AUC) | cepstral peak prominence 0.81; best older track (tilt) 0.68; older harmonicity 0.52 |
| MERT model above, held-out songs, lyrics from the aligner instead of GTSinger's exact times | segment macro-F1 0.771 → 0.693, event macro-F1 0.607 → 0.227: worse than no lyrics at all (0.708, 0.365) |
| Same split retrained with and without lyric-time jitter, aligner lyrics, thresholds tuned on aligner lyrics | with jitter: segment 0.693, event 0.329 (no lyrics: 0.665, 0.279). Without: 0.678, 0.297. Jitter lost vibrato (0.50 vs 0.56) and costs event-F1 when lyric times are exact (0.41 vs 0.56) |
| Inference window 6, 9 or 12 s (both models, thresholds tuned per window) | within noise: segment macro-F1 0.73–0.78 with no consistent order; shorter windows suited slides, longer ones falsetto |

On GTSinger the two encoders tie. MERT ranks vibrato frames better (AP 0.64 vs 0.55) and converged in 4 epochs instead of 8; the spectrogram-only model found slides better. GTSinger cannot test the labels where a pretrained encoder should matter most (ganari, nasal, vocal fry, kobushi), so compare both settings on your own data from the Models page.

Importing GTSinger needs one non-obvious step, which the importer handles. Each recording folder exhaustively labels only its own technique: natural vibrato in the "Breathy" folder is not annotated. Treating all six labels as reviewed everywhere produced vibrato F1 0.004. Scoping each clip's reviewed labels to its folder raised it to 0.66.

GTSinger's falsetto/breathy recordings are sung entirely in one mode, so those scores overstate real-song performance. Vibrato and slide are closer to real difficulty, partly because GTSinger labels whole phonemes. For comparison, the best published J-POP system (PrimaDNN′, nine labels on commercial songs) reports segment macro-F1 0.449. Expect numbers in that range on mixed real-world material until you have a few hundred examples per label.

### Getting the most accuracy

* Use isolated vocals. For full mixes, separate first (e.g. Mel-Band RoFormer via `audio-separator`).
* Annotate several singers. Rare labels (kobushi, ganari, nasal, hiccup) need on the order of a few hundred instances each.
* Pretrain, then fine-tune: `utatte import-gtsinger <GTSinger/Japanese>`, train on it, then train on your project with *warm start* from that model. Shared labels keep their heads.
* Use the per-label table on the Models page: low recall means lower the threshold via the sensitivity slider or add examples; low precision usually means inconsistent boundaries or a label definition that overlaps another.

## Command line

```bat
.venv\Scripts\utatte serve [--port 8750] [--no-browser]
.venv\Scripts\utatte train --project <pid> [--project <pid2>] [--labels vibrato,shakuri] [--ssl mert-95m|wavlm-base-plus|none] [--epochs 60] [--test-fraction 0.2] [--onset-split] [--lyric-jitter 1.0] [--init-from <model id>]
.venv\Scripts\utatte analyze song.wav --lyrics lyrics.txt --language en --model <model id> --out result.json
.venv\Scripts\utatte import-gtsinger path\to\GTSinger\Japanese [--extra]
.venv\Scripts\utatte bench-align --project <pid> [--limit 200] [--word-onsets] [--no-refine] [--no-adlibs] [--stock-aligner] [--details out.json]
.venv\Scripts\utatte train-aligner --project <pid> [--project <pid2>] [--language ja] [--epochs 2] [--freeze-layers 12] [--test-every 5]
.venv\Scripts\python -m pytest
```

Data lives in `data/` (override with `UTATTE_DATA`): `projects/` (clips, audio, annotations, cached analysis), `models/`, `aligners/` (sung lyric aligners from `train-aligner`), `sessions/`.

## Licences

The code in this repository is yours. Several components are **non-commercial**: MERT (CC BY-NC 4.0), the MMS aligner (CC BY-NC 4.0) and GTSinger (CC BY-NC-SA 4.0). A sung aligner fine-tuned on GTSinger inherits both: keep it non-commercial and share it only under CC BY-NC-SA. RMVPE weights are MIT, its architecture Apache-2.0. Qwen3-ForcedAligner is Apache-2.0. For commercial use, switch the encoder to WavLM or none and replace the aligner.

## References

* Yamamoto, Nam, Terasawa. *Analysis and detection of singing techniques in repertoires of J-POP solo singers*, ISMIR 2022 (COSIAN).
* Yamamoto, Nam, Terasawa. *PrimaDNN′: a characteristics-aware DNN customization for singing technique detection*, EUSIPCO 2023.
* Yamamoto et al. *Toward leveraging pre-trained self-supervised frontends for automatic singing voice understanding tasks*, APSIPA 2023.
* Li et al. *MERT: acoustic music understanding model with large-scale self-supervised training*, ICLR 2024.
* Wei et al. *RMVPE: a robust model for vocal pitch estimation in polyphonic music*, Interspeech 2023.
* Zhang et al. *GTSinger*, NeurIPS 2024. · Guo et al. *STARS*, ACL 2025. · Pratap et al. *MMS*, 2023.
