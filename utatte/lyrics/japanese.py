"""Lyrics text -> display tokens -> morae (with romaji for the acoustic aligner).

Japanese is tokenised with fugashi/UniDic. Each token keeps its original surface
(kanji etc.) for display and is split into morae for timing. The pronunciation
field is used for the aligner (particle は -> wa, long vowels expanded), the
orthographic reading for display. Latin-script words are kept as single units.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from itertools import groupby

SMALL_Y = {"ゃ": "a", "ゅ": "u", "ょ": "o"}
SMALL_V = {"ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o", "ゎ": "a"}
BASE = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "ゐ": "i", "ゑ": "e", "を": "o", "ん": "n", "ゔ": "vu",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o", "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ゎ": "wa",
}
VOWELS = "aiueo"
KANA_RE = re.compile(r"[\u3041-\u309f\u30a0-\u30ff]")
KANA_ONLY_RE = re.compile(r"[\u3041-\u309f\u30a0-\u30ff]+")
READING_RE = re.compile(r"[ぁ-ゖァ-ヶー]+")
LATIN_RE = re.compile(r"[A-Za-z']+")


# Readings singers use for these spellings besides the dictionary one: colloquial
# pronouns, contractions and the gikun lyricists write with ruby (宇宙 sung そら).
# They are only candidates. The recording decides, and the dictionary reading wins ties.
LYRIC_READINGS: dict[str, tuple[str, ...]] = {
    "私": ("わたし", "あたし", "わたくし"),
    "貴方": ("あなた", "きみ"), "貴女": ("あなた", "きみ"), "貴男": ("あなた", "きみ"),
    "彼方": ("かなた", "あなた"),
    "本当": ("ほんとう", "ほんと"), "本当に": ("ほんとうに", "ほんとに"),
    "明日": ("あした", "あす"), "未来": ("みらい", "あした", "あす"),
    "宇宙": ("うちゅう", "そら"), "天空": ("てんくう", "そら"), "大空": ("おおぞら", "そら"),
    "地球": ("ちきゅう", "ほし"), "惑星": ("わくせい", "ほし"),
    "永遠": ("えいえん", "とわ"), "永久": ("えいきゅう", "とわ", "とこしえ"),
    "運命": ("うんめい", "さだめ"), "宿命": ("しゅくめい", "さだめ"),
    "本気": ("ほんき", "まじ"), "真剣": ("しんけん", "まじ"),
    "現在": ("げんざい", "いま"), "瞬間": ("しゅんかん", "とき"), "時間": ("じかん", "とき"),
    "時代": ("じだい", "とき"), "季節": ("きせつ", "とき"),
    "理由": ("りゆう", "わけ"), "意味": ("いみ", "わけ"),
    "故郷": ("こきょう", "ふるさと"), "強敵": ("きょうてき", "とも"), "親友": ("しんゆう", "とも"),
    "仲間": ("なかま", "とも"), "現実": ("げんじつ", "りある"), "物語": ("ものがたり", "すとーりー"),
    "世界": ("せかい", "ここ"), "此処": ("ここ",), "何処": ("どこ",),
    "少女": ("しょうじょ", "おとめ"), "女": ("おんな", "ひと"), "男": ("おとこ", "ひと"),
    "人": ("ひと",), "今日": ("きょう",), "一人": ("ひとり",), "二人": ("ふたり",),
    "心": ("こころ", "むね"), "胸": ("むね",), "想い": ("おもい",), "記憶": ("きおく",),
    "今宵": ("こよい",), "刹那": ("せつな",), "奇跡": ("きせき",),
}
LYRIC_READING_COST = -3.0  # log-probability the audio must win back to pick one
# Other readings UniDic lists for the same word (音 おと/ね/おん, 夜 よる/よ, 故郷 こきょう/ふるさと).
DICTIONARY_READING_COST = -3.0
DICTIONARY_POS = {"名詞", "代名詞", "副詞"}  # verbs and adjectives are fixed by their okurigana
INFLECTED_POS = {"動詞", "形容詞"}
VOICED = dict(zip("がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ", "かきくけこさしすせそたちつてとはひふへほはひふへほ"))


def kata_to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "\u30a1" <= c <= "\u30f6" else c for c in unicodedata.normalize("NFKC", s))


def split_morae(kana: str) -> list[str]:
    """Split kana (either script) into morae; small kana and っ/ッ join the previous mora."""
    out: list[str] = []
    for ch in kana:
        h = kata_to_hira(ch)
        if (h in SMALL_Y or h in SMALL_V or h == "っ") and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def mora_romaji(mora: str, prev_vowel: str = "") -> str:
    core = kata_to_hira(mora).replace("っ", "")
    if not core:
        return ""
    if core == "ー":
        return prev_vowel
    head = core[0]
    rom = BASE.get(head, "")
    if len(core) == 1:
        return rom
    tail = core[1]
    if tail in SMALL_Y:
        if rom in ("shi", "chi", "ji"):
            return rom[:-1] + SMALL_Y[tail]
        if rom.endswith("i"):
            return rom[:-1] + "y" + SMALL_Y[tail]
        return rom + BASE[tail]
    if tail in SMALL_V:
        if head == "う":
            return "w" + SMALL_V[tail]
        if rom and rom[-1] in VOWELS:
            return rom[:-1] + SMALL_V[tail]
        return rom + SMALL_V[tail]
    return rom


def _last_vowel(rom: str, default: str) -> str:
    for c in reversed(rom):
        if c in VOWELS:
            return c
    return default


def romanize_morae(morae: list[str]) -> list[str]:
    out, pv = [], ""
    for m in morae:
        r = mora_romaji(m, pv)
        out.append(r)
        pv = _last_vowel(r, pv)
    return out


@lru_cache(maxsize=1)
def _tagger():
    import fugashi

    return fugashi.Tagger()


def _has_kanji(s: str) -> bool:
    return any("CJK" in unicodedata.name(c, "") for c in s)


@lru_cache(maxsize=4096)
def dictionary_readings(surface: str, reading: str, pos: str) -> tuple[tuple[str, str], ...]:
    """Other ``(reading, pronunciation)`` pairs UniDic has for ``surface`` as the same word.

    ``pos`` is the part of speech the word has in its line (see ``_standalone_words``).
    Taken from MeCab's n-best analyses of the word alone, keeping only native (wago)
    readings with that part of speech. Proper names, Sino-Japanese readings of a lone
    kanji (林 りん), entries of a different word (頭 かみ is 守), compound-internal voicing
    (心 ごころ), clipped forms (月 がっ) and fused entries that swallow a particle (室
    むろの) are left out.
    """
    if pos not in DICTIONARY_POS or not _has_kanji(surface) or not READING_RE.fullmatch(reading or "-"):
        return ()
    kanji = [c for c in surface if _has_kanji(c)]
    found: list[tuple[str, str, str]] = []
    for parse in _tagger().nbestToNodeList(surface, 8):
        if len(parse) != 1 or parse[0].is_unk:
            continue
        f = parse[0].feature
        kana = kata_to_hira(getattr(f, "kana", None) or "")
        if not READING_RE.fullmatch(kana or "-") or getattr(f, "pos2", "") == "固有名詞":
            continue
        if kana != reading and getattr(f, "goshu", "") != "和":
            continue  # sung alternatives are native readings (音 ね); 林 りん, 蛇 じゃ live in compounds
        if not all(c in (getattr(f, "lemma", None) or "") for c in kanji):
            continue
        pron = kata_to_hira(getattr(f, "pron", None) or "")
        found.append((kana, pron if READING_RE.fullmatch(pron or "-") else kana, getattr(f, "pos1", "")))
    readings = {k for k, _, p in found if p == pos} | {reading}
    out: dict[str, str] = {}
    for kana, pron, p in found:
        if p != pos or kana == reading or kana in out or kana.endswith("っ"):
            continue
        if kana[0] in VOICED and VOICED[kana[0]] + kana[1:] in readings:
            continue
        if any(kana.startswith(other) and kana != other for other in readings):
            continue
        out[kana] = pron
    return tuple(out.items())


def _standalone_words(line: str, entries: list[list]) -> list[str]:
    """Part of speech of each entry where it is a word of its own in ``line``, else "".

    A word is not on its own when MeCab reads it as a prefix or suffix here (理科室:
    室 is 接尾辞), when it touches another kanji word (脳内物質), or when the entry joins
    several dictionary words. Readings of a lone word (室 むろ) do not apply there.
    """
    nodes, pos = {}, 0
    for w in _tagger()(line):
        i = line.find(w.surface, pos)
        if i < 0:
            break
        pos = i + len(w.surface)
        nodes[(i, pos)] = getattr(w.feature, "pos1", "") or ""
    out, offset = [], 0
    spans = []
    for entry in entries:
        spans.append((offset, offset + len(entry[0])))
        offset += len(entry[0])
    for k, (entry, span) in enumerate(zip(entries, spans)):
        before = entries[k - 1][0][-1:] if k else ""
        after = entries[k + 1][0][:1] if k + 1 < len(entries) else ""
        fused = _has_kanji(before) or _has_kanji(after)
        out.append("" if fused else nodes.get(span, ""))
    return out


def restore_script(surface: str, reading: str) -> str:
    """Write the kana of ``surface`` in a reading in its own script: 夜ナ夜ナ + よなよな -> よナよナ."""
    parts, pattern = [], ""
    for kanji, run in ((k, "".join(g)) for k, g in groupby(surface, _has_kanji)):
        if kanji:
            parts.append(None)
            pattern += "(.+?)"
        elif KANA_ONLY_RE.fullmatch(run):
            parts.append(run)
            pattern += re.escape(kata_to_hira(run))
        else:
            return reading
    match = re.fullmatch(pattern, reading)
    if not match:
        return reading
    groups = iter(match.groups())
    return "".join(next(groups) if part is None else part for part in parts)


def _folded_words(line: str) -> list[tuple[int, int, str, str]]:
    """Kanji words MeCab finds once katakana in ``line`` is read as hiragana.

    Lyrics often write okurigana or a reduplicated syllable in katakana (夜ナ夜ナ), which
    splits a dictionary word into pieces read on their own (よる|ナ|よる|ナ).
    Returns ``(start, end, reading, pronunciation)`` for each word that spans katakana.
    """
    folded = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in line)
    if folded == line:
        return []
    out, pos = [], 0
    for w in _tagger()(folded):
        i = folded.find(w.surface, pos)
        if i < 0:
            return out
        pos = i + len(w.surface)
        if w.is_unk or not _has_kanji(w.surface) or line[i:pos] == w.surface:
            continue
        kana = kata_to_hira(getattr(w.feature, "kana", None) or "")
        pron = kata_to_hira(getattr(w.feature, "pron", None) or "") or kana
        if READING_RE.fullmatch(kana or "-") and READING_RE.fullmatch(pron):
            out.append((i, pos, kana, pron))
    return out


def _merge_folded(line: str, entries: list[list]) -> list[list]:
    """Join entries that together spell one katakana-folded dictionary word (see ``_folded_words``).

    The folded word's reading becomes the default and the pieces' joined reading the
    alternative, so the recording can still overrule it.
    """
    words = _folded_words(line)
    if not words:
        return entries
    offsets = [0]
    for entry in entries:
        offsets.append(offsets[-1] + len(entry[0]))
    if offsets[-1] != len(line):
        return entries
    for a, b, kana, pron in reversed(words):
        if a not in offsets or b not in offsets:
            continue
        i, j = offsets.index(a), offsets.index(b)
        group = entries[i:j]
        if j - i < 2 or not all(e[1] for e in group):
            continue
        surface = line[a:b]
        joined = ("".join(e[1] for e in group), "".join(kata_to_hira(e[2]) for e in group))
        entries[i:j] = [[surface, restore_script(surface, kana), pron, joined]]
        offsets[i + 1:j + 1] = [b]
    return entries


def _is_kana_or_kanji(s: str) -> bool:
    for c in s:
        name = unicodedata.name(c, "")
        if "CJK" in name or "HIRAGANA" in name or "KATAKANA" in name:
            return True
    return False


def _token_entries(line: str, alternatives: dict | None = None) -> list[tuple[str, str, str]]:
    """Return ``(surface, display_reading_hira, pron_hira)`` per token in ``line``."""
    out = []
    inflected = set()  # verbs and adjectives: their okurigana fix the reading
    pos = 0
    for w in _tagger()(line):
        surface = w.surface
        # Preserve whitespace that MeCab drops between tokens.
        idx = line.find(surface, pos)
        if idx > pos:
            out.append((line[pos:idx], "", ""))
        pos = (idx if idx >= 0 else pos) + len(surface)
        f = w.feature
        kana = getattr(f, "kana", None) or ""
        pron = getattr(f, "pron", None) or ""
        if not _is_kana_or_kanji(surface):
            out.append((surface, "", ""))
            continue
        if kana in ("", "*"):
            kana = surface
        if pron in ("", "*"):
            pron = kana
        if KANA_ONLY_RE.fullmatch(unicodedata.normalize("NFKC", surface)):
            # Kana as written is what is sung; only particles (は, へ, を) change sound.
            # The reading keeps the original script so katakana words display as written.
            pron_h = kata_to_hira(pron) if getattr(f, "pos1", "") == "助詞" else kata_to_hira(surface)
            out.append((surface, unicodedata.normalize("NFKC", surface), pron_h))
            continue
        if getattr(f, "pos1", "") in INFLECTED_POS:
            inflected.add(len(out))
        out.append((surface, kata_to_hira(kana), kata_to_hira(pron)))
    if pos < len(line):
        out.append((line[pos:], "", ""))
    return _contextual_readings(out, alternatives, inflected)


def _contextual_readings(entries: list[tuple[str, str, str]], alternatives: dict | None,
                         inflected: set[int] = frozenset()) -> list[tuple[str, str, str]]:
    """Join model edges at common tokenizer boundaries, retaining the original text.

    Where the model and UniDic disagree, the model's reading is used and UniDic's kept
    as the alternative, except for a single verb or adjective (``inflected`` entry
    indices). There the dictionary, which knows the word from its okurigana, was right
    in 17 of 19 disagreements in the bundled lyrics (進む すすむ, not すさむ; 愛して あい,
    not いとし), so its reading is used and the model's kept as the alternative.
    """
    from bisect import bisect_right
    from .reading_model import predict

    text = "".join(entry[0] for entry in entries)
    if not any("CJK" in unicodedata.name(c, "") for c in text):
        return entries
    # Predict in normalized coordinates. Keep source tokens and their spelling.
    offsets = [0]
    for surface, _, _ in entries:
        offsets.append(offsets[-1] + len(unicodedata.normalize("NFKC", surface).replace("|", "")))
    normalized = unicodedata.normalize("NFKC", text).replace("|", "")
    if len(normalized) != offsets[-1]:
        return entries
    edges = predict(normalized)
    if not edges:
        return entries
    output = []
    i = 0
    edge_index = 0
    while i < len(entries):
        if offsets[i] == offsets[i + 1]:
            output.append(entries[i])
            i += 1
            continue
        j = i + 1
        start_edge = edge_index
        while edge_index < len(edges):
            end = edges[edge_index][1]
            edge_index += 1
            if end >= offsets[j]:
                if end == offsets[j]:
                    break
                j = bisect_right(offsets, end - 1)
                if offsets[j] == end:
                    break
        group = entries[i:j]
        surface = "".join(item[0] for item in group)
        predicted = kata_to_hira("".join(r for _, _, r in edges[start_edge:edge_index]))
        current = kata_to_hira("".join(item[1] for item in group))
        if (predicted != current and READING_RE.fullmatch(predicted) and j == i + 1 and i in inflected
                and READING_RE.fullmatch(current)):
            if alternatives is not None:
                alternatives[len(output)] = (predicted, predicted)
            output.append(entries[i])
        elif predicted != current and READING_RE.fullmatch(predicted) and any("CJK" in unicodedata.name(c, "") for c in surface):
            if alternatives is not None and READING_RE.fullmatch(current):
                alternatives[len(output)] = (current, "".join(item[2] for item in group))
            output.append((surface, predicted, predicted))
        else:
            output.extend(group)
        i = j
    return output


def correct_reading(token: dict, reading: str) -> dict:
    """Replace one sung reading, preserving available alignment boundaries."""
    reading = kata_to_hira(reading.strip())
    if not READING_RE.fullmatch(reading):
        raise ValueError("Enter a reading in hiragana or katakana.")
    units = split_morae(reading)
    old = token.get("morae", [])
    start, end = token.get("start"), token.get("end")
    if old:
        start, end = old[0].get("start"), old[-1].get("end")
    morae = []
    for i, (kana, romaji) in enumerate(zip(units, romanize_morae(units))):
        a, b = None, None
        if len(units) == len(old):
            a, b = old[i].get("start"), old[i].get("end")
        elif start is not None and end is not None:
            a = round(start + (end - start) * i / len(units), 3)
            b = round(start + (end - start) * (i + 1) / len(units), 3)
        morae.append({"kana": kana, "romaji": romaji, "start": a, "end": b})
    return {**token, "reading": reading, "corrected": True, "morae": morae, "start": start, "end": end}


def parse_lyrics(text: str, *, candidates: bool = False) -> list[dict]:
    """Tokenise lyrics into display tokens with morae.

    Each token: ``{"surface", "reading", "line", "morae": [{"kana", "romaji", "start", "end"}]}``.
    Tokens without morae (spaces, punctuation) are kept for faithful display.
    """
    tokens: list[dict] = []
    for li, raw in enumerate(text.splitlines()):
        line = raw.strip()
        if not line:
            continue
        entries = []
        alternatives = {}
        for ei, (surface, reading, pron) in enumerate(_token_entries(line, alternatives)):
            # MeCab splits unknown kana words character by character; glue small kana,
            # sokuon and long-vowel marks back onto the previous token.
            if reading and entries and entries[-1][1] and kata_to_hira(reading[0]) in "ゃゅょぁぃぅぇぉゎっー":
                entries[-1][0] += surface
                entries[-1][1] += reading
                entries[-1][2] += pron
                if entries[-1][3]:
                    a, b = entries[-1][3]
                    entries[-1][3] = (a + reading, b + pron)
            else:
                entries.append([surface, reading, pron, alternatives.get(ei)])
        entries = _merge_folded(line, entries)
        word_pos = _standalone_words(line, entries) if candidates else [""] * len(entries)
        prev_vowel = ""
        for (surface, reading, pron, alternative), pos in zip(entries, word_pos):
            if reading and READING_RE.fullmatch(reading):
                disp = split_morae(reading)
                pron_m = split_morae(pron)
                rom = []
                for pm in pron_m:
                    r = mora_romaji(pm, prev_vowel)
                    rom.append(r)
                    prev_vowel = _last_vowel(r, prev_vowel)
                if len(disp) != len(pron_m):
                    rom = romanize_morae(disp)
                morae = [{"kana": d, "romaji": r, "start": None, "end": None} for d, r in zip(disp, rom) if r or d]
            elif LATIN_RE.search(surface):
                rom = "".join(LATIN_RE.findall(surface)).lower().replace("'", "")
                morae = [{"kana": surface, "romaji": rom, "start": None, "end": None}]
                prev_vowel = _last_vowel(rom, prev_vowel)
            else:
                morae = []
            tokens.append({"surface": surface, "reading": reading, "line": li, "morae": morae})
            if candidates and alternative:
                units = split_morae(alternative[0])
                rom = romanize_morae(split_morae(alternative[1]))
                if len(units) != len(rom):
                    rom = romanize_morae(units)
                tokens[-1]["alternative"] = {"reading": alternative[0], "morae": [
                    {"kana": k, "romaji": r, "start": None, "end": None} for k, r in zip(units, rom)]}
            if candidates and morae:
                key = unicodedata.normalize("NFKC", surface)
                taken = {kata_to_hira(reading), (tokens[-1].get("alternative") or {}).get("reading")}
                extra = []
                for r in LYRIC_READINGS.get(key, ()):
                    if r not in taken:
                        extra.append(reading_candidate(r, LYRIC_READING_COST))
                        taken.add(r)
                for r, p in dictionary_readings(key, kata_to_hira(reading), pos):
                    if r not in taken:
                        extra.append(reading_candidate(r, DICTIONARY_READING_COST, p))
                        taken.add(r)
                if extra:
                    tokens[-1]["alternatives"] = extra
    return tokens


def reading_candidate(reading: str, cost: float, pron: str | None = None) -> dict:
    units = split_morae(reading)
    rom = romanize_morae(split_morae(pron)) if pron else []
    if len(rom) != len(units):
        rom = romanize_morae(units)
    return {"reading": reading, "cost": cost, "morae": [
        {"kana": k, "romaji": r, "start": None, "end": None} for k, r in zip(units, rom)]}


def iter_morae(tokens: list[dict]):
    for ti, tok in enumerate(tokens):
        for mi, m in enumerate(tok["morae"]):
            yield ti, mi, m


def update_token_times(tokens: list[dict]) -> None:
    for tok in tokens:
        starts = [m["start"] for m in tok["morae"] if m.get("start") is not None]
        ends = [m["end"] for m in tok["morae"] if m.get("end") is not None]
        tok["start"] = min(starts) if starts else None
        tok["end"] = max(ends) if ends else None
