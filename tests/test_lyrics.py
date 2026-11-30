import numpy as np

from utatte.lyrics.align import ctc_viterbi
from utatte.lyrics.japanese import parse_lyrics, romanize_morae, split_morae


def morae_of(text):
    return [(m["kana"], m["romaji"]) for t in parse_lyrics(text) for m in t["morae"]]


def test_kanji_reading_and_particles():
    toks = parse_lyrics("君の名は")
    assert [t["surface"] for t in toks] == ["君", "の", "名", "は"]
    assert toks[0]["reading"] == "きみ"
    assert morae_of("君の名は")[-1] == ("は", "wa")  # particle pronounced "wa"


def test_small_kana_long_vowels_and_sokuon():
    assert romanize_morae(split_morae("しゃっきーん")) == ["sha", "ki", "i", "n"]
    assert morae_of("キャッチー") == [("キャッ", "kya"), ("チ", "chi"), ("ー", "i")]
    # MeCab splits unknown kana words; small kana must be glued back
    assert ("みゅ", "myu") in morae_of("きゃりーぱみゅぱみゅ")


def test_latin_and_lines():
    toks = parse_lyrics("Love you\n歌って")
    assert [t["line"] for t in toks if t["morae"]] == [0, 0, 1, 1]
    assert morae_of("Love")[0] == ("Love", "love")


def test_ctc_viterbi_recovers_onsets():
    T, V = 60, 4  # blank + 3 symbols
    lp = np.full((T, V), -8.0)
    lp[:, 0] = -0.1
    onsets = {1: 10, 2: 25, 3: 40}
    for sym, t0 in onsets.items():
        lp[t0 : t0 + 3, sym] = -0.05
        lp[t0 : t0 + 3, 0] = -6
    first = ctc_viterbi(lp, [1, 2, 3], blank=0)
    assert list(first) == [10, 25, 40]


def test_ctc_viterbi_repeated_symbols():
    T = 40
    lp = np.full((T, 2), -8.0)
    lp[:, 0] = -0.1
    for t0 in (5, 20):
        lp[t0 : t0 + 4, 1] = -0.05
        lp[t0 : t0 + 4, 0] = -6
    assert list(ctc_viterbi(lp, [1, 1], blank=0)) == [5, 20]


def test_contextual_readings_preserve_surface_and_alternate(monkeypatch):
    from utatte.lyrics import reading_model

    # A contextual model can group a compound across dictionary boundaries.
    monkeypatch.setattr(reading_model, "predict", lambda _: ((0, 3, "まるきばし"), (3, 4, "へ")))
    tokens = parse_lyrics("丸木橋へ", candidates=True)
    assert [t["surface"] for t in tokens] == ["丸木橋", "へ"]
    assert tokens[0]["reading"] == "まるきばし"
    assert tokens[0]["alternative"]["reading"] != tokens[0]["reading"]
    assert tokens[1]["morae"][0]["romaji"] == "e"


def test_audio_disambiguation_uses_the_recording():
    from utatte.lyrics.align import _choose_readings

    class Aligner:
        blank = 0

        def encode(self, text):
            return [{"a": 1, "i": 2}[char] for char in text]

    lp = np.full((18, 3), -12.0)
    lp[:, 0] = -0.1
    lp[5:10, 0] = -12
    lp[5:10, 2] = -0.01
    token = {"reading": "あ", "morae": [{"romaji": "a"}],
             "alternative": {"reading": "い", "morae": [{"romaji": "i"}]}}
    _choose_readings([token], lp, Aligner())
    assert token == {"reading": "い", "morae": [{"romaji": "i"}], "heard": True}


def test_correct_reading_keeps_boundaries_and_surface():
    from utatte.lyrics.japanese import correct_reading
    import pytest

    original = {"surface": "昨日", "reading": "さくじつ", "morae": [
        {"kana": k, "romaji": "", "start": s, "end": e}
        for k, s, e in [("さ", 1.0, 1.1), ("く", 1.1, 1.3), ("じ", 1.3, 1.5), ("つ", 1.5, 1.8)]]}
    result = correct_reading(original, "ｷﾉｳ")
    assert result["reading"] == "きのう" and result["surface"] == "昨日"
    assert result["corrected"] and result["start"] == 1 and result["end"] == 1.8
    assert original["reading"] == "さくじつ"
    assert correct_reading(result, "キノオ")["morae"][1]["end"] == result["morae"][1]["end"]
    with pytest.raises(ValueError):
        correct_reading(original, "昨日")


def test_gtsinger_keeps_recorded_mora_boundaries_across_rests():
    from utatte.importers.gtsinger import _lyrics

    text, tokens = _lyrics([{"word": "あ", "start_time": 0, "end_time": .4},
                            {"word": "い", "start_time": 1, "end_time": 2}])
    assert text == "あい"
    assert [(m["start"], m["end"]) for t in tokens for m in t["morae"]] == [(0, .4), (1, 2)]


def test_realign_keeps_a_correction_when_another_line_changes(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from utatte import pipeline
    from utatte.lyrics import align, reading_model
    from utatte.lyrics.japanese import correct_reading

    monkeypatch.setattr(reading_model, "predict", lambda _: ())
    previous = parse_lyrics("空へ")
    previous[0] = correct_reading(previous[0], "くう")
    captured = []
    monkeypatch.setattr(pipeline.ana, "load_audio_cache", lambda _: np.zeros(2400))
    monkeypatch.setattr(align, "align_tokens", lambda tokens, *_, **__: captured.extend(tokens))
    result = pipeline.align_lyrics(SimpleNamespace(out_dir=tmp_path, midi=None), "空へ\n明日", previous)
    assert result[0]["reading"] == "くう" and captured[0]["corrected"]
    assert result[-1]["line"] == 1


def test_english_words_contractions_and_export():
    from utatte.lyrics import correct_reading, parse_lyrics
    from utatte.pipeline import annotated_lyrics_text

    text = "Don’t stop, café!\nSing  again."
    tokens = parse_lyrics(text, "en")
    sung = [t for t in tokens if t["morae"]]
    assert [[m["romaji"] for m in t["morae"]] for t in sung] == [["don't"], ["stop"], ["ca", "fe"], ["sing"], ["a", "gain"]]
    assert [t["line"] for t in sung] == [0, 0, 0, 1, 1]
    tokens[0]["morae"][0].update(start=.24, end=.6)
    tokens[0] = correct_reading(tokens[0], "do not")
    assert tokens[0]["morae"] == [{"kana": "do", "romaji": "do", "start": .24, "end": .42},
                                  {"kana": "not", "romaji": "not", "start": .42, "end": .6}]
    assert annotated_lyrics_text(tokens, [], {}) == text


def test_english_syllable_timing_and_explicit_reading():
    from utatte.lyrics import correct_reading, parse_lyrics
    from utatte.pipeline import attach_events

    for language in ("en", "ja", "zh"):
        word, = parse_lyrics("Beautiful", language)
        assert [m["kana"] for m in word["morae"]] == ["Beau", "ti", "ful"]
    phrase = parse_lyrics("Couldn’t stop singing", "en")
    assert [[m["kana"] for m in t["morae"]] for t in phrase if t["morae"]] == [
        ["Could", "n’t"], ["stop"], ["sing", "ing"]]
    edges = [.1, .23, .8, 1.4]
    for unit, start, end in zip(word["morae"], edges, edges[1:]):
        unit.update(start=start, end=end)
    word = correct_reading(word, "Beau-tee-ful")
    assert [(m["kana"], m["start"], m["end"]) for m in word["morae"]] == [
        ("Beau", .1, .23), ("tee", .23, .8), ("ful", .8, 1.4)]
    event = {"label": "vibrato", "start": .30, "end": .90}
    attach_events([word], [event], {"vibrato": {"anchor": "span", "category": "pitch"}})
    assert event["anchor_mora"] == [0, 1] and event["morae"] == [[0, 1], [0, 2]]


def test_mandarin_context_tones_and_mixed_lyrics():
    from utatte.lyrics import correct_reading, parse_lyrics
    from utatte.pipeline import annotated_lyrics_text

    text = "银行，你好！\n愛 love"
    tokens = parse_lyrics(text, "zh")
    assert [t["reading"] for t in tokens if t["morae"]] == ["yín", "háng", "nǐ", "hǎo", "ài", "love"]
    assert tokens[1]["morae"][0]["romaji"] == "hang"
    assert tokens[-1]["language"] == "en"
    tokens[1]["morae"][0].update(start=1.1, end=1.6)
    tokens[1] = correct_reading(tokens[1], "xing2")
    assert tokens[1]["morae"] == [{"kana": "xíng", "romaji": "xing", "start": 1.1, "end": 1.6}]
    assert annotated_lyrics_text(tokens, [], {}) == text


def test_switching_from_japanese_discards_incompatible_readings(monkeypatch):
    from types import SimpleNamespace
    from utatte import pipeline
    from utatte.lyrics import align, correct_reading, parse_lyrics

    old = [correct_reading({"surface": "山", "line": 0, "morae": []}, "やま")]
    monkeypatch.setattr(pipeline.ana, "load_audio_cache", lambda _: np.zeros(2400))
    monkeypatch.setattr(align, "align_tokens", lambda *_, **__: None)
    result = pipeline.align_lyrics(SimpleNamespace(out_dir=None, midi=None), "山", old, "zh")
    assert result == parse_lyrics("山", "zh")


def test_split_mandarin_reading_accepts_numbered_tones_and_keeps_rest():
    from utatte.lyrics import correct_reading

    token = {"surface": "女", "language": "zh", "morae": [
        {"kana": "nǚ", "romaji": "nu", "start": 1, "end": 1.2},
        {"kana": "a", "romaji": "a", "start": 1.6, "end": 2}]}
    result = correct_reading(token, "nv3 a1")
    assert result["reading"] == "nǚ ā"
    assert [(m["start"], m["end"]) for m in result["morae"]] == [(1, 1.2), (1.6, 2)]


def test_multilingual_import_preserves_word_intervals_and_rests():
    from utatte.importers.gtsinger import _lyrics

    for lang, words, text in [("en", ["Come", "home"], "Come home"), ("zh", ["银", "行"], "银行")]:
        source, tokens = _lyrics([{"word": words[0], "start_time": .1, "end_time": .4},
                                  {"word": words[1], "start_time": .8, "end_time": 1}], lang)
        assert source == text
        assert [(t["start"], t["end"]) for t in tokens if t["morae"]] == [(.1, .4), (.8, 1)]
        if lang == "zh":
            assert tokens[-1]["reading"] == "háng"


class _Chars:
    """Toy CTC model: blank is 0, each vowel its own symbol."""

    blank = 0
    vocab = {"a": 1, "i": 2, "u": 3, "e": 4, "o": 5, "n": 6, "w": 7, "k": 8}

    def encode(self, text):
        return [self.vocab[c] for c in text if c in self.vocab]


def _emissions(spans, frames=60):
    lp = np.full((frames, 9), -12.0)
    lp[:, 0] = -0.05
    for symbol, a, b in spans:
        lp[a:b, 0] = -12
        lp[a:b, symbol] = -0.01
    return lp


def _mora(romaji):
    return {"kana": romaji, "romaji": romaji, "start": None, "end": None}


def test_lyric_reading_candidates_are_offered_and_chosen_by_the_audio(monkeypatch):
    from utatte.lyrics import reading_model
    from utatte.lyrics.align import _choose_readings

    monkeypatch.setattr(reading_model, "predict", lambda _: ())
    token, = [t for t in parse_lyrics("私", candidates=True) if t["morae"]]
    assert "あたし" in [alt["reading"] for alt in token["alternatives"]]
    # Sung "a-ta-shi": the recording has no "w", so the colloquial reading wins.
    token = {"surface": "私", "reading": "わたし", "morae": [_mora("wa"), _mora("a")],
             "alternatives": [{"reading": "あたし", "cost": -3.0, "morae": [_mora("a"), _mora("a")]}]}
    _choose_readings([token], _emissions([(1, 5, 10), (1, 20, 25)]), _Chars())
    assert token["reading"] == "あたし" and token["heard"] and "alternatives" not in token
    # The dictionary reading wins when the audio has it.
    token = {"surface": "私", "reading": "わたし", "morae": [_mora("wa"), _mora("a")],
             "alternatives": [{"reading": "あたし", "cost": -3.0, "morae": [_mora("a"), _mora("a")]}]}
    _choose_readings([token], _emissions([(7, 3, 5), (1, 5, 10), (1, 20, 25)]), _Chars())
    assert token["reading"] == "わたし" and "heard" not in token


def test_mandarin_offers_sung_pinyin_only_as_candidates():
    tokens = parse_lyrics_any("我的", "zh", candidates=True)
    assert tokens[1]["reading"] == "de" and [a["reading"] for a in tokens[1]["alternatives"]] == ["dí"]
    assert "alternatives" not in parse_lyrics_any("我的", "zh")[1]


def parse_lyrics_any(text, language, **kw):
    from utatte.lyrics import parse_lyrics as parse

    return parse(text, language, **kw)


def test_extra_sung_syllable_is_inserted_only_at_an_onset():
    from utatte.lyrics.align import _choose_readings, _insert_fillers

    words = lambda: [{"surface": "き", "reading": "き", "line": 0, "morae": [_mora("ki")]},
                     {"surface": "い", "reading": "い", "line": 0, "morae": [_mora("i")]}]
    # Audio: "ki" ... "o" ... "i". The text has no "o".
    lp = _emissions([(8, 4, 6), (2, 6, 9), (5, 25, 30), (2, 45, 50)])
    closed = np.full(len(lp), -np.inf)
    tokens = words()
    assert _choose_readings(tokens, lp, _Chars(), closed) == []
    gate = closed.copy()
    gate[22:32] = 0.0
    tokens = words()
    inserted = _choose_readings(tokens, lp, _Chars(), gate)
    assert [(ti, f["surface"], f["inserted"]) for ti, f in inserted] == [(1, "お", True)]
    _insert_fillers(tokens, inserted)
    assert [t["surface"] for t in tokens] == ["き", "お", "い"] and tokens[1]["line"] == 0
    # Silence there: no insertion even where the gate is open.
    assert _choose_readings(words(), _emissions([(8, 4, 6), (2, 6, 9), (2, 45, 50)]), _Chars(), gate) == []


def test_filler_that_repeats_the_previous_vowel_is_not_offered():
    from utatte.lyrics.align import _slot_fillers

    prev = {"morae": [{"romaji": "ka"}]}
    nxt = {"morae": [{"romaji": "o"}]}
    offered = {text for text, _, _ in _slot_fillers(prev, nxt)}
    assert "あ" not in offered and "お" not in offered and "え" in offered


def test_inserted_syllables_stay_out_of_the_text_and_realignment(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from utatte import pipeline
    from utatte.lyrics import align, reading_model
    from utatte.pipeline import annotated_lyrics_text

    monkeypatch.setattr(reading_model, "predict", lambda _: ())
    tokens = parse_lyrics("空へ")
    filler = {"surface": "あ", "reading": "あ", "line": 0, "inserted": True, "morae": [_mora("a")]}
    tokens.insert(1, filler)
    assert annotated_lyrics_text(tokens, [], {}) == "空(あ)へ"
    tokens[0]["corrected"] = True
    seen = []
    monkeypatch.setattr(pipeline.ana, "load_audio_cache", lambda _: np.zeros(2400))
    monkeypatch.setattr(align, "align_tokens", lambda toks, *_, **kw: seen.append((toks, kw)))
    result = pipeline.align_lyrics(SimpleNamespace(out_dir=tmp_path, midi=None), "空へ", tokens, adlibs=False)
    assert [t["surface"] for t in result] == ["空", "へ"] and seen[0][1] == {"adlibs": False}


def test_qwen_onsets_refine_only_where_both_models_agree(monkeypatch):
    from utatte.lyrics import align

    starts = np.array([1.0, 2.0, 3.0, 4.0])
    monkeypatch.setattr(align, "_qwen_onsets", lambda *_: np.array([1.04, 2.5, np.nan, 3.95]))
    refined = align.refine_onsets([], np.zeros(16000 * 5), starts, agree=0.1)
    assert list(refined) == [1.04, 2.0, 3.0, 3.95]
    # Off, or the second model failing, leaves the CTC onsets untouched.
    assert list(align.refine_onsets([], np.zeros(16000 * 5), starts, agree=0)) == list(starts)
    monkeypatch.setattr(align, "_qwen_onsets", lambda *_: (_ for _ in ()).throw(OSError("offline")))
    assert list(align.refine_onsets([], np.zeros(16000 * 5), starts, agree=0.1)) == list(starts)


def test_benchmark_matches_onsets_by_text_position():
    from utatte.lyrics.benchmark import onset_points

    ref = [{"surface": "強", "line": 0, "morae": [{"kana": "つよ", "romaji": "tsuyo", "start": 1.0}]},
           {"surface": "く", "line": 0, "morae": [{"kana": "く", "romaji": "ku", "start": 1.5}]}]
    pred = [{"surface": "強く", "line": 0, "morae": [
        {"kana": "つ", "romaji": "tsu", "start": 1.1}, {"kana": "よ", "romaji": "yo", "start": 1.3},
        {"kana": "く", "romaji": "ku", "start": 1.6}]},
        {"surface": "あ", "line": 0, "inserted": True, "morae": [{"kana": "あ", "romaji": "a", "start": 2.0}]}]
    want, got = onset_points(ref), onset_points(pred)
    assert {k: round(got[k] - want[k], 3) for k in want.keys() & got.keys()} == {("c", 0, 0): 0.1, ("c", 0, 1): 0.1}


def test_syllable_before_a_rest_ends_with_its_own_voice():
    from utatte.lyrics.align import sung_end

    midi = np.full(300, np.nan)  # 100 frames per second
    midi[10:80] = 64.0  # the syllable from 0.1 s ...
    midi[83:86] = 64.0  # ... and a 30 ms tracker dropout it bridges, so its voice ends at 0.86 s
    midi[150:170] = 71.0  # a breath or backing-vocal blip in the rest, 1.5-1.7 s
    # The next syllable starts at 2.5 s. Ending at the last voiced frame gave 1.75 s.
    assert sung_end(midi, 0.1, 2.5) == 0.91
    midi[86:120] = 64.0  # held on to 1.2 s
    assert sung_end(midi, 0.1, 2.5) == 1.25
    assert sung_end(midi, 0.1, 1.0) == 1.0  # never past the next onset
    assert sung_end(np.full(300, np.nan), 0.5, 2.0) == 0.8  # nothing voiced: a short default


def test_dictionary_readings_are_offered_without_rendaku_or_other_words(monkeypatch):
    from utatte.lyrics import reading_model
    from utatte.lyrics.japanese import dictionary_readings

    monkeypatch.setattr(reading_model, "predict", lambda _: ())
    token = next(t for t in parse_lyrics("夢の音", candidates=True) if t["surface"] == "音")
    assert token["reading"] == "おと" and "ね" in [a["reading"] for a in token["alternatives"]]
    assert "よ" in dict(dictionary_readings("夜", "よる", "名詞"))
    assert "ごころ" not in dict(dictionary_readings("心", "こころ", "名詞"))  # compound-internal voicing
    assert "かみ" not in dict(dictionary_readings("頭", "あたま", "名詞"))  # 守, another word
    assert "むろの" not in dict(dictionary_readings("室", "しつ", "名詞"))  # swallows a particle
    assert dictionary_readings("描", "えが", "動詞") == ()  # verbs keep their okurigana reading


def test_words_inside_compounds_get_no_standalone_readings(monkeypatch):
    from utatte.lyrics import reading_model

    monkeypatch.setattr(reading_model, "predict", lambda _: ())
    words = {t["surface"]: t for t in parse_lyrics("理科室の鍵 心拍数の上昇", candidates=True)}
    assert words["室"]["reading"] == "しつ" and "alternatives" not in words["室"]  # not 室 むろ
    assert "alternatives" not in words["数"]  # not 数 かず


def test_the_dictionary_reading_wins_for_verbs(monkeypatch):
    from utatte.lyrics import reading_model

    # A contextual model that misreads the verb: its reading becomes the alternative.
    monkeypatch.setattr(reading_model, "predict", lambda text: ((0, 2, "すさむ"),))
    token, = [t for t in parse_lyrics("進む", candidates=True) if t["morae"]]
    assert token["reading"] == "すすむ" and token["alternative"]["reading"] == "すさむ"


def test_katakana_okurigana_is_read_as_one_word(monkeypatch):
    from utatte.lyrics import reading_model

    monkeypatch.setattr(reading_model, "predict", lambda _: ())
    token, = [t for t in parse_lyrics("夜ナ夜ナ", candidates=True) if t["morae"]]
    assert token["surface"] == "夜ナ夜ナ" and token["reading"] == "よナよナ"
    assert [m["romaji"] for m in token["morae"]] == ["yo", "na", "yo", "na"]
    assert token["alternative"]["reading"] == "よるナよるナ"


def _word(reading, romaji, alternative, cost=-3.0):
    return {"surface": "的", "reading": reading, "language": "zh", "line": 0, "morae": [_mora(romaji)],
            "alternatives": [{"reading": alternative, "cost": cost, "morae": [_mora(alternative)]}]}


def test_a_repeated_word_shares_the_reading_the_recording_shows():
    from utatte.lyrics.align import _choose_readings

    def tokens():
        filler = {"surface": "あ", "reading": "a", "line": 0, "morae": [_mora("a")]}
        return [_word("e", "e", "i"), dict(filler), _word("e", "e", "i"), dict(filler), _word("e", "e", "i")]

    # The first occurrence clearly says "i"; the other two lean "i" by less than its cost.
    lp = _emissions([(2, 5, 10), (1, 15, 20), (1, 35, 40)], frames=60)
    for frame in (25, 45):
        lp[frame, 0], lp[frame, 2], lp[frame, 4] = -12.0, -0.5, -2.0
    words = tokens()
    _choose_readings(words, lp, _Chars())
    assert [words[i]["reading"] for i in (0, 2, 4)] == ["i", "i", "i"]
    # An occurrence that clearly says "e" keeps it.
    lp[45, 2], lp[45, 4] = -12.0, -0.01
    lp[44:47, 0], lp[44:47, 4] = -12.0, -0.01
    words = tokens()
    _choose_readings(words, lp, _Chars())
    assert [words[i]["reading"] for i in (0, 2, 4)] == ["i", "i", "e"]


def test_a_word_the_model_does_not_hear_keeps_its_dictionary_reading():
    from utatte.lyrics.align import _choose_readings

    # Silence for the acoustic model: the shorter candidate would win on length alone.
    token = {"surface": "先", "reading": "さき", "line": 0, "morae": [_mora("ka"), _mora("i")],
             "alternatives": [{"reading": "せん", "cost": -3.0, "morae": [_mora("e"), _mora("n")]}]}
    lp = np.full((40, 9), -12.0)
    lp[:, 0] = -0.001
    _choose_readings([token], lp, _Chars())
    assert token["reading"] == "さき"


def test_unheard_syllables_do_not_pile_onto_one_note_onset():
    from utatte.lyrics.align import ctc_viterbi

    lp = np.full((60, 4), -11.0)
    lp[:, 0] = -0.001
    bonus = np.zeros(60)
    for onset in (10, 30, 50):
        bonus[onset - 1:onset + 2] = 2.5
    vowels = np.ones(3, dtype=bool)
    collapsed = ctc_viterbi(lp, [1, 2, 3], 0, bonus, vowels)
    assert np.diff(collapsed).min() <= 1
    spread = ctc_viterbi(lp, [1, 2, 3], 0, bonus, vowels, groups=np.arange(3), min_frames=3)
    assert list(spread) == [11, 31, 51]


def test_aligner_training_cuts_long_clips_at_line_breaks():
    from utatte.lyrics.train_aligner import MAX_CLIP_S, SR, _pieces, held_out

    def token(line, start, romaji):
        return {"line": line, "morae": [{"romaji": romaji, "start": start, "end": start + 1.0}]}

    audio = np.zeros(int(70 * SR), dtype=np.float32)
    clip = {"lyrics": [token(0, 1.0, "a"), token(0, 10.0, "i"), token(1, 25.0, "u"), token(2, 40.0, "e"),
                       token(3, 60.0, "o")]}
    pieces = _pieces(clip, audio)
    assert [text for _, text in pieces] == ["aiu", "eo"]
    assert all(len(a) / SR <= MAX_CLIP_S for a, _ in pieces)
    # Untimed long clips are skipped; short ones are used whole.
    clip["lyrics"][2]["morae"][0]["start"] = None
    assert _pieces(clip, audio) == []
    assert [text for _, text in _pieces(clip, audio[: 5 * SR])] == ["aiueo"]
    # Both singers' takes of one title land on the same side of the split.
    assert held_out("JA-Tenor-1/さんぽ", 5) == held_out("JA-Soprano-1/さんぽ", 5)


def _two_lines():
    def word(text, line, edges):
        return {"surface": text, "reading": text, "line": line, "morae": [
            {"kana": k, "romaji": "", "start": s, "end": e} for k, s, e in zip(text, edges, edges[1:])]}
    return [word("そら", 0, [0.5, 1.0, 1.5]), word("うみ", 1, [1.7, 2.3, 2.9])]


def test_symbols_follow_their_technique_placement():
    from utatte.labels import default_labels
    from utatte.pipeline import annotated_lyrics_text, attach_events

    labels = {lab["id"]: lab for lab in default_labels()}
    tokens = _two_lines()
    events = [
        {"label": "staccato", "start": 1.4, "end": 1.56},  # glottal cut at the end of ら
        {"label": "breath", "start": 1.52, "end": 1.68},  # inhale before the next line
        {"label": "slide", "start": 1.6, "end": 1.9},  # glide arriving early in う
        {"label": "breath", "start": 0.1, "end": 0.4},  # inhale before the first syllable
        {"label": "shakuri", "start": 1.7, "end": 1.8},
    ]
    attach_events(tokens, events, labels)
    assert [ev["anchor_mora"] for ev in events] == [[0, 1], [0, 1], [0, 1], [0, 0], [1, 0]]
    # between-syllable marks stay on the line the breath or glide leaves
    assert annotated_lyrics_text(tokens, events, labels) == ",そら•,⌒\n⤴うみ"
