"""Language-specific display units and romanized targets for the shared CTC aligner."""

import gzip
import re
import unicodedata
from functools import lru_cache
from importlib.resources import files
from typing import Literal

from . import japanese

Language = Literal["ja", "en", "zh"]

# Keep internal apostrophes in English words. Split Han runs separately so the
# Mandarin dictionary can resolve polyphonic characters in phrase context.
HAN = r"㐀-䶿一-鿿豈-﫿〇\U00020000-\U000323af"
LATIN = r"A-Za-zÀ-ÖØ-öø-ÿĀ-žＡ-Ｚａ-ｚ"
WORD = rf"[{LATIN}]+(?:['’][{LATIN}]+)*"
PARTS = re.compile(rf"[{HAN}]+|{WORD}|\s+|.", re.DOTALL)


# Characters singers often pronounce another way than the spoken reading
# (的 sung dí in older songs, 谁 shuí/shéi). Only candidates: the recording decides.
SUNG_PINYIN = {
    "的": ("dí",), "地": ("dì",), "谁": ("shuí", "shéi"), "那": ("nèi", "nà"), "哪": ("něi", "nǎ"),
    "这": ("zhèi", "zhè"), "了": ("liǎo", "le"), "血": ("xiě", "xuè"), "得": ("děi", "de"), "着": ("zháo", "zhe"),
}
SUNG_PINYIN_COST = -3.0


def _target(reading: str) -> str:
    folded = unicodedata.normalize("NFKD", reading.casefold().replace("’", "'"))
    return "".join(c for c in folded if "a" <= c <= "z" or c == "'")


@lru_cache(maxsize=1)
def _english_dictionary() -> dict[str, str]:
    # Grady Ward's public-domain Moby Hyphenator II, in its original MacRoman encoding.
    # https://github.com/Hyneman/moby-project/blob/672f6bdca054c42d375f065ffee87e8ceba0c242/moby/mhyph/mhyph.txt
    with files(__package__).joinpath("mhyph.txt.gz").open("rb") as raw:
        with gzip.open(raw, "rt", encoding="mac_roman") as source:
            entries = (line.strip().lower() for line in source)
            return {entry.replace("•", ""): entry for entry in entries}


@lru_cache(maxsize=1)
def _english_splitter():
    from syllabreak import Syllabreak

    return Syllabreak("-")


def _english_syllables(reading: str) -> list[str]:
    syllables = []
    for word in reading.split():
        if "-" in word:  # A singer can specify the exact division in Edit readings.
            syllables.extend(word.split("-"))
            continue
        normalized = unicodedata.normalize("NFKC", word).replace("’", "'")
        entry = _english_dictionary().get(normalized.lower())
        parts = entry.split("•") if entry else _english_splitter().syllabify(normalized, lang="eng").split("-")
        # Slice the original spelling to keep its capitalization, apostrophes and script.
        if sum(map(len, parts)) != len(word) or not all(parts):
            syllables.append(word)
            continue
        offset = 0
        for part in parts:
            syllables.append(word[offset:offset + len(part)])
            offset += len(part)
    return syllables


def _units(reading: str, language: Language) -> list[dict]:
    parts = _english_syllables(reading) if language == "en" else reading.split()
    return [{"kana": part, "romaji": target, "start": None, "end": None}
            for part in parts if (target := _target(part))]


def _token(surface: str, reading: str, line: int, language: Language) -> dict:
    return {"surface": surface, "line": line, "reading": reading, "language": language, "morae": _units(reading, language)}


def parse_lyrics(text: str, language: Language = "ja", *, candidates: bool = False) -> list[dict]:
    if language == "ja":
        tokens = japanese.parse_lyrics(text, candidates=candidates)
        expand_english_words(tokens)
        return tokens
    if language not in ("en", "zh"):
        raise ValueError("Choose Japanese, English or Mandarin.")
    tokens = []
    for line, raw in enumerate(text.splitlines()):
        for part in PARTS.findall(raw):
            if language == "zh" and re.fullmatch(rf"[{HAN}]+", part):
                from pypinyin import Style, lazy_pinyin

                readings = lazy_pinyin(part, style=Style.TONE, errors=lambda chars: [""] * len(chars))
                for ch, reading in zip(part, readings):
                    tokens.append(_token(ch, reading, line, "zh"))
                    extra = [r for r in SUNG_PINYIN.get(ch, ()) if _target(r) != _target(reading)] if candidates else []
                    if extra:
                        tokens[-1]["alternatives"] = [{"reading": r, "cost": SUNG_PINYIN_COST, "morae": _units(r, "zh")}
                                                      for r in extra]
            elif re.fullmatch(WORD, part):
                tokens.append(_token(part, part, line, "en"))
            else:
                tokens.append(_token(part, "", line, language))
    return tokens


def correct_reading(token: dict, reading: str) -> dict:
    language = token.get("language", "ja")
    if language == "ja":
        return japanese.correct_reading(token, reading)
    reading = unicodedata.normalize("NFC", reading.strip())
    if language == "zh":
        from pypinyin.contrib.tone_convert import to_tone

        syllables = reading.lower().replace("u:", "ü").replace("v", "ü").split()
        if not syllables or not all(re.fullmatch(r"[a-züêāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜńňǹḿ]+[1-5]?", s) for s in syllables):
            raise ValueError("Enter pinyin such as hǎo or hao3. Separate syllables with spaces.")
        reading = " ".join(to_tone(s) for s in syllables)
    elif language != "en" or not re.fullmatch(rf"{WORD}(?:[ -]{WORD})*", reading):
        raise ValueError("Enter the sung word or words in Latin letters.")
    updated = {**token, "reading": reading, "corrected": True, "morae": _units(reading, language)}
    _keep_timing(updated, token)
    return updated


def _keep_timing(updated: dict, previous: dict) -> None:
    old, units = previous.get("morae") or [], updated["morae"]
    start, end = previous.get("start"), previous.get("end")
    if old:
        if old[0].get("start") is not None:
            start = old[0]["start"]
        if old[-1].get("end") is not None:
            end = old[-1]["end"]
    if len(old) == len(units):
        for unit, prior in zip(units, old):
            unit.update(start=prior.get("start"), end=prior.get("end"))
    elif start is not None and end is not None:
        edges = [start, *(round(start + (end - start) * i / len(units), 3)
                          for i in range(1, len(units))), end]
        for unit, left, right in zip(units, edges, edges[1:]):
            unit.update(start=left, end=right)
    elif units:
        units[0]["start"], units[-1]["end"] = start, end
    updated.update(start=start, end=end)


def expand_english_words(tokens: list[dict]) -> bool:
    """Split word-only English units, including Latin words in Japanese lyrics."""
    changed = False
    for token in tokens:
        if token.get("corrected") or len(token["morae"]) != 1:
            continue
        reading = token.get("reading", "")
        if token.get("language", "ja") == "ja" and not reading and re.fullmatch(WORD, token["surface"]):
            reading = token["surface"]
        elif token.get("language") != "en":
            continue
        units = _units(reading, "en")
        if len(units) > 1:
            updated = {"morae": units}
            _keep_timing(updated, token)
            token.update(updated)
            changed = True
    return changed
