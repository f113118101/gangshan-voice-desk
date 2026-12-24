"""Voice layer: speech -> text (ASR) and text -> speech (TTS).

- ASR: NKUST iAI "Asr" (Whisper large-v3-turbo, OpenAI audio API). It writes simplified
  Chinese, so the text is converted to Traditional Chinese (Taiwan) with OpenCC, then
  cleaned (Chinese digits in phone numbers -> 0912345678, common mis-hearings fixed).
- TTS: edge-tts (Microsoft neural voices, no key). The reply is first rewritten for the
  ear: no markdown, no emoji, no source line, NT$600 -> 600 元, 2026-12-27 -> 12月27日.
"""
import asyncio
import os
import re
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")


def _env(name, default=""):
    value = os.getenv(name, "").strip()
    return value or default


ASR_API_URL = _env("ASR_API_URL", _env("LLM_API_URL", "https://www.iai.nkust.edu.tw/aihub/v1/"))
ASR_API_KEY = _env("ASR_API_KEY", _env("API_KEY"))
ASR_MODEL = _env("ASR_MODEL", "Asr")
TTS_VOICE = _env("TTS_VOICE", "zh-TW-HsiaoChenNeural")
TTS_RATE = _env("TTS_RATE", "+8%")
TTS_ENGINE = _env("TTS_ENGINE", "edge").lower()   # edge (edge-tts, default) | iai (NKUST Speaker)
IAI_TTS_MODEL = _env("TTS_MODEL", "Speaker")
ASR_TIMEOUT_SEC = 40

# Words Whisper often gets wrong in this domain (heard -> correct).
FIXES = {
    "崗山": "岡山", "剛山": "岡山", "港山": "岡山",
    "羽毛球": "羽球", "與球": "羽球", "雨球": "羽球", "語球": "羽球", "瑜伽": "瑜珈", "空中瑜伽": "空中瑜珈",
    "私人教室": "私人教練", "私教": "私人教練",
    "游泳館": "游泳池",
}
ZH_DIGIT = {"零": "0", "〇": "0", "○": "0", "一": "1", "么": "1", "幺": "1", "二": "2", "兩": "2", "三": "3",
            "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}

_client = None
_cc = None


class VoiceError(Exception):
    """ASR or TTS failed; the message is safe to show to the customer."""


def _get_client():
    global _client
    if _client is None:
        if not ASR_API_KEY:
            raise VoiceError("語音辨識尚未設定 API 金鑰（.env 的 API_KEY）。")
        _client = OpenAI(base_url=ASR_API_URL, api_key=ASR_API_KEY, timeout=ASR_TIMEOUT_SEC, max_retries=1)
    return _client


def _to_traditional(text):
    global _cc
    if _cc is None:
        from opencc import OpenCC
        _cc = OpenCC("s2twp")
    return _cc.convert(text)


def _digits_run(match):
    return "".join(ZH_DIGIT[ch] for ch in match.group(0))


def clean_transcript(text):
    """Simplified -> Traditional, fix domain words, spoken digit strings -> numbers."""
    text = _to_traditional((text or "").strip())
    for wrong, right in FIXES.items():
        text = text.replace(wrong, right)
    # 7+ spoken digits in a row (a phone number): 零九一二三四五六七八 -> 0912345678
    text = re.sub(f"[{''.join(ZH_DIGIT)}]{{7,}}", _digits_run, text)
    # digits split by spaces or dashes: 0912 345 678 / 0912-345-678 -> 0912345678
    text = re.sub(r"(?<!\d)(09\d{2})[\s\-－]?(\d{3})[\s\-－]?(\d{3})(?!\d)", r"\1\2\3", text)
    return text


def transcribe(audio_path):
    """Audio file -> (cleaned text, raw text, seconds)."""
    if not audio_path or not os.path.exists(audio_path) or os.path.getsize(audio_path) < 2000:
        raise VoiceError("沒有收到聲音，請按下麥克風再說一次。")
    t0 = time.perf_counter()
    try:
        with open(audio_path, "rb") as f:
            result = _get_client().audio.transcriptions.create(model=ASR_MODEL, file=f, language="zh")
    except VoiceError:
        raise
    except Exception as e:  # network, 429, server error
        raise VoiceError(f"語音辨識暫時無法使用，請改用打字（{type(e).__name__}）。") from e
    raw = (getattr(result, "text", "") or "").strip()
    return clean_transcript(raw), raw, time.perf_counter() - t0


# ---------- text -> speech ----------
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def _date_words(m):
    return f"{int(m.group(2))}月{int(m.group(3))}日"


def speakable(text):
    """Rewrite a chat reply so it sounds natural when read aloud."""
    t = text or ""
    t = re.sub(r"[（(]\s*出處[:：][^）)]*[）)]", "", t)          # source line is for the screen only
    t = re.sub(r"`|\*\*|__|#+\s*", "", t)                        # markdown
    t = re.sub(r"^\s*[-•·]\s*", "", t, flags=re.M)               # bullets
    t = _EMOJI.sub("", t)
    t = re.sub(r"NT\$\s?([\d,]+)", lambda m: m.group(1).replace(",", "") + " 元", t)
    t = re.sub(r"(\d{4})-(\d{2})-(\d{2})", _date_words, t)
    t = re.sub(r"(\d{1,2}):00(?!\d)", r"\1點", t)
    t = re.sub(r"(\d{1,2}):(\d{2})", lambda m: f"{int(m.group(1))}點{int(m.group(2))}分", t)
    t = re.sub(r"(09\d{2})x{3}(\d{3})", r"\1 叉叉叉 \2", t)       # masked phone
    t = re.sub(r"\(07\)\s?625-0666", "07 625 0666", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


async def _save_speech(text, path):
    import edge_tts
    await edge_tts.Communicate(text, TTS_VOICE, rate=TTS_RATE).save(path)


def _iai_speech(text, path):
    r = _get_client().audio.speech.create(model=IAI_TTS_MODEL, input=text, voice="alloy")
    with open(path, "wb") as f:
        f.write(r.content)


def synthesize(text, out_dir=None):
    """Reply text -> (audio path or None, seconds, engine). Never raises: no voice is better than no answer.

    Tries edge-tts first (natural Taiwan voices), then the NKUST Speaker model as a backup."""
    spoken = speakable(text)
    if not spoken:
        return None, 0.0, None
    out_dir = out_dir or tempfile.gettempdir()
    stamp = int(time.time() * 1000)
    t0 = time.perf_counter()
    engines = ["edge", "iai"] if TTS_ENGINE != "iai" else ["iai", "edge"]
    for engine in engines:
        path = os.path.join(out_dir, f"reply_{stamp}.{'mp3' if engine == 'edge' else 'wav'}")
        for attempt in range(2 if engine == "edge" else 1):  # edge-tts sometimes fails once
            try:
                if engine == "edge":
                    asyncio.run(_save_speech(spoken, path))
                else:
                    _iai_speech(spoken, path)
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    return path, time.perf_counter() - t0, engine
            except Exception as e:
                print(f"TTS {engine} failed (attempt {attempt + 1}): {type(e).__name__}: {str(e)[:120]}")
    return None, time.perf_counter() - t0, None
