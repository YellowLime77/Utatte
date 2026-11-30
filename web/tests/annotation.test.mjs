import assert from "node:assert/strict";
import { after, test } from "node:test";
import { createServer } from "vite";

const server = await createServer({
  configFile: false,
  optimizeDeps: { noDiscovery: true, include: [] },
  server: { middlewareMode: true, hmr: false },
});
after(() => server.close());
const { applyLyricEdit, cutLyric, readingInput, silenceLyrics } = await server.ssrLoadModule("/src/lyricEdits.ts");
const { attachToLyrics, flattenMorae } = await server.ssrLoadModule("/src/notation.ts");
const tokens = [{ surface: "空", line: 0, reading: "そら", start: 0, end: 1.5, morae: [
  { kana: "そ", romaji: "so", start: 0, end: 0.75 },
  { kana: "ら", romaji: "ra", start: 0.75, end: 1.5 },
] }];

const unit = { ti: 0, mi: 0, start: 0, end: .75 };

test("a knife click splits just the timed syllable, preserving its spelling and pronunciation", () => {
  const [word] = cutLyric(tokens, unit, .4003);
  assert.deepEqual(word.morae.map(m => [m.kana, m.start, m.end]), [["そ", 0, .4], ["そ", .4, .75], ["ら", .75, 1.5]]);
  assert.equal(word.morae[1].romaji, "so");
  assert.equal(word.morae[2], tokens[0].morae[1]);
  assert.equal(word.surface, "空");
  assert.equal(tokens[0].morae[0].end, .75);
});

test("a rest drag works in either direction and stops at the syllable edges", () => {
  const spans = (a, b) => cutLyric(tokens, unit, a, b)[0].morae.map(m => [m.start, m.end]);
  assert.deepEqual(spans(.6, .4), [[0, .4], [.6, .75], [.75, 1.5]]);
  assert.deepEqual(spans(.4, 1), [[0, .4], [.75, 1.5]]);
  assert.deepEqual(spans(.4, -.1), [[.4, .75], [.75, 1.5]]);
  assert.equal(cutLyric(tokens, unit, .4, -.1)[0].start, .4);
  assert.equal(cutLyric(tokens, unit, .4, 1)[0].reading, tokens[0].reading);
});

test("knife guards against stale timings, empty pieces and removing the entire syllable", () => {
  for (const [a, b] of [[0, 0], [.75, .75], [0, .75], [0, .0004], [.8, .9], [NaN, .5]])
    assert.equal(cutLyric(tokens, unit, a, b), tokens);
  assert.equal(cutLyric(tokens, { ...unit, mi: 1 }, .5), tokens);
  const precise = [{ ...tokens[0], morae: [{ ...tokens[0].morae[0], end: .7504 }] }];
  const [trimmed] = cutLyric(precise, { ...unit, end: .7504 }, .4, .7504);
  assert.deepEqual(trimmed.morae.map(m => [m.start, m.end]), [[0, .4]]);
});

test("deleting a syllable leaves its time silent and keeps the neighbours where they were", () => {
  const [word] = silenceLyrics(tokens, [unit]);
  assert.deepEqual(word.morae.map(m => [m.kana, m.start, m.end]), [["ら", .75, 1.5]]);
  assert.equal(word.reading, "ら");
  assert.equal(word.start, .75);
  assert.equal(word.surface, "空");
  assert.equal(word.corrected, true);
  assert.equal(tokens[0].morae.length, 2);
});

test("deleting a whole word keeps it in the written lyrics but untimed", async () => {
  const [word] = silenceLyrics(tokens, [{ ti: 0, mi: null, start: 0, end: 1.5 }]);
  assert.deepEqual(word.morae, []);
  assert.equal(word.start, null);
  assert.equal(word.end, null);
  assert.equal(word.surface, "空");
  assert.equal(word.reading, "そら");
  const both = silenceLyrics(tokens, [unit, { ti: 0, mi: 1, start: .75, end: 1.5 }])[0];
  assert.deepEqual([both.morae.length, both.start], [0, null]);
  assert.equal(silenceLyrics(tokens, [{ ...unit, end: .7 }]), tokens, "stale timings are ignored");
  const cleared = await applyLyricEdit(tokens, "空", "ja", { ...unit, kind: "reading" }, "  ");
  assert.deepEqual(cleared.lyrics[0].morae.map(m => m.kana), ["ら"]);
});

test("written corrections preserve a separate source draft and the hand-timed reading", async () => {
  const edit = { kind: "surface", ti: 0, mi: null, start: 0, end: 1.5 };
  const value = "宇宙";
  const result = await applyLyricEdit(tokens, "空", "ja", edit, value);
  assert.equal(result.lyricsText, "宇宙");
  assert.deepEqual(result.lyrics[0].morae, tokens[0].morae);
  const withDraft = await applyLyricEdit(tokens, "different source", "ja", edit, value);
  assert.equal(withDraft.lyricsText, undefined);
  assert.equal(withDraft.sourceDiverged, true);
  assert.equal(readingInput("kyo", "ja"), "きょ");
});

test("entering a phrase in a gap distributes only the new syllables and preserves adjacent text", async t => {
  t.mock.method(globalThis, "fetch", async (url, request) => {
    assert.equal(url, "/api/lyrics/parse");
    assert.deepEqual(JSON.parse(request.body), { text: "again", language: "en" });
    return Response.json([{ surface: "again", reading: "again", line: 0, language: "en",
      morae: ["a", "gain"].map(kana => ({ kana, romaji: kana, start: null, end: null })) }]);
  });
  const existing = [{ surface: "Sing", reading: "Sing", line: 0, language: "en",
    morae: [{ kana: "Sing", romaji: "sing", start: 0, end: 1 }] }];
  const result = await applyLyricEdit(existing, "Sing", "en", { kind: "insert", start: 2, end: 3 }, "again");
  assert.equal(result.lyricsText, "Sing again");
  assert.deepEqual(result.lyrics.flatMap(t => t.morae.map(m => [m.start, m.end])), [[0, 1], [2, 2.5], [2.5, 3]]);
  assert.equal(result.lyrics[0], existing[0]);
});

test("each placement attaches a symbol to the syllable the lyric sheet writes it next to", () => {
  const word = (text, line, edges) => ({ surface: text, reading: text, line,
    morae: [...text].map((kana, i) => ({ kana, romaji: "", start: edges[i], end: edges[i + 1] })) });
  const units = flattenMorae([word("そら", 0, [.5, 1, 1.5]), word("うみ", 1, [1.7, 2.3, 2.9])]);
  const breath = { category: "timbre", anchor: "between" }, slide = { category: "pitch", anchor: "between" };
  const at = (start, end, label) => attachToLyrics(units, { start, end }, label);
  // between-syllable marks stay after the syllable they leave, even across a line break
  assert.deepEqual(at(1.52, 1.68, breath), { morae: [[0, 1]], anchor_mora: [0, 1] });
  assert.deepEqual(at(1.6, 1.9, slide).anchor_mora, [0, 1]);
  assert.deepEqual(at(.95, 1.15, slide).anchor_mora, [0, 0]);
  assert.deepEqual(at(.1, .4, breath).anchor_mora, [0, 0]);
  assert.deepEqual(at(1.4, 1.56, { category: "timbre", anchor: "end" }), { morae: [[0, 1]], anchor_mora: [0, 1] });
  assert.deepEqual(at(.6, 1.4, { category: "pitch", anchor: "span" }), { morae: [[0, 0], [0, 1]], anchor_mora: [0, 1] });
  assert.deepEqual(at(.6, 1.4, { category: "timbre", anchor: "span" }).anchor_mora, [0, 0]);
});

test("an ad-lib the aligner inserted is removed when deleted and never written into the source lyrics", async () => {
  const { replaceSourceWord } = await server.ssrLoadModule("/src/wordTiming.ts");
  const adlib = { surface: "あ", reading: "あ", line: 0, inserted: true, start: 1.6, end: 2,
    morae: [{ kana: "あ", romaji: "a", start: 1.6, end: 2 }] };
  const withAdlib = [...tokens, adlib];
  assert.deepEqual(silenceLyrics(withAdlib, [{ ti: 1, mi: 0, start: 1.6, end: 2 }]), tokens);
  assert.deepEqual(silenceLyrics(withAdlib, [{ ti: 1, mi: null, start: 1.6, end: 2 }]), tokens);
  // Editing a written word next to it still updates the source text, which never shows the ad-lib.
  assert.equal(replaceSourceWord("空", withAdlib, 0, "宙"), "宙");
  assert.equal(replaceSourceWord("空", withAdlib, 1, "お"), null);
});
