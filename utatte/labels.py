"""Default singing-technique taxonomy.

Each label is an independent binary track, so techniques can overlap freely
(e.g. falsetto + vibrato). ``category`` separates pitch ornaments from
phonation/timbre states (pitch labels are only decoded on voiced frames, so
anything that happens in silence, such as a breath, must be timbre). ``anchor``
is the placement of the symbol on the lyric sheet: ``start`` before the syllable
where the event begins, ``end`` after the syllable where it ends, ``between``
between the two syllables it joins or separates, and ``span`` above the syllables
it covers, with a bar under each. Projects store their own copy, so everything
here can be edited per project.
"""

from __future__ import annotations

import copy

DEFAULT_LABELS: list[dict] = [
    {
        "id": "vibrato", "name": "Vibrato", "name_ja": "ビブラート", "symbol": "∿", "color": "#4f9dff",
        "category": "pitch", "anchor": "span", "key": "1", "min_duration": 0.2, "merge_gap": 0.08,
        "description": "Regular periodic pitch oscillation (about 4-8 Hz) on a sustained note.",
    },
    {
        "id": "shakuri", "name": "Shakuri (scoop)", "name_ja": "しゃくり", "symbol": "⤴", "color": "#ff9f43",
        "category": "pitch", "anchor": "start", "key": "2", "min_duration": 0.03, "merge_gap": 0.03,
        "description": "Note starts below its target and slides up into it. Region: from the low start to arrival at the target.",
    },
    {
        "id": "fall", "name": "Fall", "name_ja": "フォール", "symbol": "⤵", "color": "#ee5253",
        "category": "pitch", "anchor": "end", "key": "3", "min_duration": 0.03, "merge_gap": 0.03,
        "description": "Pitch drops away at the end of a note (into silence or a breath).",
    },
    {
        "id": "kobushi", "name": "Kobushi", "name_ja": "こぶし", "symbol": "〽", "color": "#a55eea",
        "category": "pitch", "anchor": "span", "key": "4", "min_duration": 0.04, "merge_gap": 0.05,
        "description": "Short ornamental pitch turn or flick within or between notes (not periodic like vibrato).",
    },
    {
        "id": "bend_up_end", "name": "Bend up (note end)", "name_ja": "語尾上げ", "symbol": "↑", "color": "#feca57",
        "category": "pitch", "anchor": "end", "key": "5", "min_duration": 0.03, "merge_gap": 0.03,
        "description": "Pitch rises at the end of a note before it stops.",
    },
    {
        "id": "bend_down_start", "name": "Bend down (note start)", "name_ja": "上からの入り", "symbol": "↓", "color": "#ff6b81",
        "category": "pitch", "anchor": "start", "key": "6", "min_duration": 0.03, "merge_gap": 0.03,
        "description": "Note starts above its target and drops into it.",
    },
    {
        "id": "slide", "name": "Slide (between notes)", "name_ja": "ポルタメント", "symbol": "⌒", "color": "#1dd1a1",
        "category": "pitch", "anchor": "between", "key": "7", "min_duration": 0.05, "merge_gap": 0.03,
        "description": "Audible continuous glide from one note to the next.",
    },
    {
        "id": "hiccup", "name": "Hiccup", "name_ja": "ヒーカップ", "symbol": "ʔ", "color": "#c8d6e5",
        "category": "pitch", "anchor": "span", "key": "8", "min_duration": 0.02, "merge_gap": 0.02,
        "description": "Brief abrupt flip or catch in the voice, often a jump up into falsetto.",
    },
    {
        "id": "falsetto", "name": "Falsetto", "name_ja": "ファルセット", "symbol": "ᶠ", "color": "#48dbfb",
        "category": "timbre", "anchor": "span", "key": "q", "min_duration": 0.08, "merge_gap": 0.06,
        "description": "Light, breathy head-register phonation (裏声).",
    },
    {
        "id": "ganari", "name": "Ganari (growl)", "name_ja": "がなり", "symbol": "≋", "color": "#e17055",
        "category": "timbre", "anchor": "span", "key": "w", "min_duration": 0.06, "merge_gap": 0.06,
        "description": "Rough, distorted, growled tone (rasp / subharmonics).",
    },
    {
        "id": "vocal_fry", "name": "Vocal fry", "name_ja": "エッジボイス", "symbol": "ᵉ", "color": "#fdcb6e",
        "category": "timbre", "anchor": "start", "key": "e", "min_duration": 0.03, "merge_gap": 0.04,
        "description": "Creaky, pulsed low phonation, typically at note onsets.",
    },
    {
        "id": "nasal", "name": "Nasal", "name_ja": "鼻声", "symbol": "ⁿ", "color": "#81ecec",
        "category": "timbre", "anchor": "span", "key": "r", "min_duration": 0.06, "merge_gap": 0.06,
        "description": "Strongly nasal resonance (including deliberately nasal vowels).",
    },
    {
        "id": "breathy", "name": "Breathy", "name_ja": "ウィスパー", "symbol": "ʰ", "color": "#b2bec3",
        "category": "timbre", "anchor": "span", "key": "t", "min_duration": 0.06, "merge_gap": 0.06,
        "description": "Audible air in the tone (whispery / breathy phonation).",
    },
    {
        "id": "breath", "name": "Breath", "name_ja": "ブレス", "symbol": ",", "color": "#7bed9f",
        "category": "timbre", "anchor": "between", "min_duration": 0.08, "merge_gap": 0.05,
        "description": "Audible intake of breath between notes or phrases. Region: the inhale itself, usually in the gap between syllables.",
    },
    {
        "id": "staccato", "name": "Staccato", "name_ja": "スタッカート", "symbol": "•", "color": "#f368e0",
        "category": "timbre", "anchor": "end", "min_duration": 0.03, "merge_gap": 0.03,
        "description": "Note cut off by a glottal stop, rather than released into a breath or joined legato to the next. Region: the end of the note through the glottal closure.",
    },
]


def default_labels() -> list[dict]:
    return copy.deepcopy(DEFAULT_LABELS)


def label_ids(labels: list[dict]) -> list[str]:
    return [lab["id"] for lab in labels]
