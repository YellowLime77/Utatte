import type { LyricLanguage } from "../types";
import type { Script } from "../notation";

export function LanguageSelect({ value, onChange, disabled }: {
  value: LyricLanguage; onChange: (value: LyricLanguage) => void; disabled?: boolean;
}) {
  return (
    <label>
      Lyric language
      <select value={value} disabled={disabled} onChange={(e) => onChange(e.target.value as LyricLanguage)}>
        <option value="ja">Japanese</option>
        <option value="en">English</option>
        <option value="zh">Mandarin Chinese</option>
      </select>
    </label>
  );
}

export function ScriptSelect({ language, value, onChange }: {
  language: LyricLanguage; value: Script; onChange: (script: Script) => void;
}) {
  if (language === "en") return null;
  return (
    <select aria-label="Lyric script" value={value} onChange={(e) => onChange(e.target.value as Script)}>
      <option value="original">Original lyrics</option>
      {language === "zh" ? <option value="pinyin">Pinyin</option> : <>
        <option value="hiragana">Hiragana</option>
        <option value="katakana">Katakana</option>
      </>}
    </select>
  );
}
