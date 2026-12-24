"""Real-time voice mode: browser <-> this server <-> Gemini Live API.

The browser streams microphone audio (16 kHz, 16-bit PCM) over a WebSocket. This module
forwards it to a Gemini Live session and streams the spoken answer (24 kHz PCM) back.
Gemini Live does the listening, thinking and speaking in one model, and can be interrupted.

The center's knowledge stays in OUR code: Gemini gets the same 13 tools as the text agent
(prices, classes, coach slots, bookings, RAG rule search). When it calls a tool, we run
tools.execute_tool() here and send the result back, so answers come from our data.
"""
import asyncio
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

import prompts
import tools
import voice

load_dotenv(Path(__file__).resolve().parent / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "").strip() or "gemini-3.8-live"
LIVE_VOICE = os.getenv("GEMINI_LIVE_VOICE", "").strip() or "Kore"
MIC_MIME = "audio/pcm;rate=16000"

VOICE_RULES = """

## 6. Voice line (this conversation is spoken, in real time)
- You are talking on a voice line. Speak Taiwan Mandarin (台灣華語) in a warm, natural tone. If the caller speaks English, answer in English.
- Keep every answer short: one to three spoken sentences. Never read lists, tables or markdown aloud.
- This overrides part 3: in voice mode NEVER say a source line such as (出處：…) or a file name. The screen shows the sources.
- Say prices like 「四十元」, dates like 「十二月二十六日星期六」, and times like 「晚上七點」.
- Phone numbers: repeat them digit by digit to confirm, for example 「零九一二、三四五、六七八，對嗎？」.
- Names can be misheard: before a booking, spell back the name and ask the caller to confirm.
- While you wait for a tool, you may say one short filler such as 「我幫您查一下」.
- search_rules: put the caller's whole question in "query", with the who / what / which place, for example 「游泳池可以帶五歲小孩嗎 兒童入池規定」, never a single word like 「游泳池」. If nothing is found, try once more with other words before you say there is no data.
- When asked to greet at the start, say one sentence: 「您好，這裡是岡山運動中心語音客服，請問需要什麼服務？」 If the caller's first message is already a question, answer it directly without a greeting.
"""


class LiveUnavailable(Exception):
    pass


def _client():
    if not GEMINI_API_KEY:
        raise LiveUnavailable("GEMINI_API_KEY is not set in .env")
    from google import genai
    return genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1alpha"})


def _declarations():
    from google.genai import types
    decls = []
    for schema in tools.TOOL_SCHEMAS:
        fn = schema["function"]
        decls.append(types.FunctionDeclaration(name=fn["name"], description=fn["description"],
                                               parameters_json_schema=fn["parameters"]))
    return [types.Tool(function_declarations=decls)]


def _config():
    from google.genai import types
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=prompts.build_system_prompt() + VOICE_RULES,
        tools=_declarations(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=LIVE_VOICE))),
    )


def _short(result):
    """One readable line about a tool result for the screen (no phone numbers or tokens)."""
    if not isinstance(result, dict):
        return str(result)[:120]
    if "error" in result:
        return f"錯誤：{result['error']}"[:160]
    if result.get("found") is False:
        return "查無資料"
    status = result.get("status")
    if status == "preview":
        return "內容已整理好，等客人說「確認」"
    if status in ("booked", "enrolled", "waitlisted"):
        text = f"完成！編號 {result.get('booking_id', '?')}"
        if result.get("enrollment_status") == "waitlist":
            text += f"（候補第 {result.get('waitlist_position', '?')} 位）"
        return text
    if status == "cancelled":
        return "已取消"
    if result.get("transferred"):
        return f"已轉接真人客服 · 案件 {result.get('case_id', '')}"
    if "total" in result:
        return f"合計 {result['total']} 元"
    if result.get("cheapest_plan"):
        return f"最划算：{result['cheapest_plan']}"
    if isinstance(result.get("sessions"), list):
        ss = result["sessions"]
        if not ss:
            return "沒有符合的場次"
        first = ss[0]
        return f"{len(ss)} 堂 · 最近 {first.get('date', '')} {first.get('start_time', '')}，剩 {first.get('spots_left', '?')} 位"
    if isinstance(result.get("coaches"), list):
        return f"{len(result['coaches'])} 位教練有空檔"
    if isinstance(result.get("bookings"), list):
        return f"{len(result['bookings'])} 筆預約"
    if isinstance(result.get("results"), list):
        rs = result["results"]
        if rs and "doc" in rs[0]:  # rule search (RAG): which document and section
            return "、".join(f"{r.get('doc', '')}／{r.get('section', '')}" for r in rs[:3])
        return "、".join(f"{r.get('name', '')} {r.get('price', '')}元" for r in rs[:3])
    return "完成"


async def bridge(ws):
    """Run one call. `ws` is a starlette WebSocket that is already accepted."""
    from google.genai import types

    async def send(event):
        try:
            await ws.send_text(json.dumps(event, ensure_ascii=False))
        except Exception:
            pass

    try:
        client = _client()
    except LiveUnavailable as e:
        await send({"type": "error", "text": str(e)})
        return

    t_start = time.perf_counter()
    async with client.aio.live.connect(model=LIVE_MODEL, config=_config()) as session:
        await send({"type": "ready", "model": LIVE_MODEL})
        # Ask the model to greet first, so the caller hears that the line is open.
        # Skip it when the caller starts the call with a typed or clicked question (?greet=0).
        if ws.query_params.get("greet", "1") != "0":
            await session.send_realtime_input(text="（來電已接通，請用一句話問候）")
        state = {"last_user_audio": None, "first_audio_logged": False}

        async def upstream():
            """Browser -> Gemini: microphone audio and control messages."""
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    return
                if msg.get("bytes"):
                    if _loud(msg["bytes"]):  # remember when the caller last spoke, to measure the reply delay
                        state["last_user_audio"] = time.perf_counter()
                        state["first_audio_logged"] = False
                    await session.send_realtime_input(audio=types.Blob(data=msg["bytes"], mime_type=MIC_MIME))
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    if data.get("type") == "hangup":
                        return
                    if data.get("type") == "text" and data.get("text"):  # typed or clicked question during the call
                        state["last_user_audio"] = time.perf_counter()  # measure the reply delay from here too
                        state["first_audio_logged"] = False
                        await session.send_realtime_input(text=data["text"])

        async def downstream():
            """Gemini -> browser: audio, live captions, tool calls."""
            while True:
                async for r in session.receive():
                    if r.tool_call:
                        responses = []
                        for fc in r.tool_call.function_calls:
                            args = dict(fc.args or {})
                            await send({"type": "tool_start", "name": fc.name, "args": _safe_args(args)})
                            t0 = time.perf_counter()
                            result = await asyncio.to_thread(tools.execute_tool, fc.name, args)
                            sec = time.perf_counter() - t0
                            await send({"type": "tool_end", "name": fc.name, "sec": round(sec, 2),
                                        "summary": _short(result), "result": _screen_result(fc.name, result)})
                            responses.append(types.FunctionResponse(id=fc.id, name=fc.name,
                                                                    response={"result": result}))
                        await session.send_tool_response(function_responses=responses)
                        continue
                    sc = r.server_content
                    if not sc:
                        continue
                    if sc.interrupted and state["last_user_audio"]:  # ignore the flag before the caller has spoken
                        await send({"type": "interrupted"})
                    if sc.input_transcription and sc.input_transcription.text:
                        # Gemini may write simplified characters: show Traditional Chinese (Taiwan)
                        await send({"type": "user_text", "text": voice.clean_transcript(sc.input_transcription.text)})
                    if sc.output_transcription and sc.output_transcription.text:
                        await send({"type": "bot_text", "text": sc.output_transcription.text})
                    if sc.model_turn:
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                if state["last_user_audio"] and not state["first_audio_logged"]:
                                    state["first_audio_logged"] = True
                                    lag = time.perf_counter() - state["last_user_audio"]
                                    await send({"type": "latency", "sec": round(lag, 2)})
                                await ws.send_bytes(part.inline_data.data)
                    if sc.turn_complete:
                        await send({"type": "turn_complete"})

        up = asyncio.create_task(upstream())
        down = asyncio.create_task(downstream())
        done, pending = await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            if task.exception() and not isinstance(task.exception(), asyncio.CancelledError):
                await send({"type": "error", "text": f"{type(task.exception()).__name__}: {task.exception()}"[:300]})
        await send({"type": "ended", "sec": round(time.perf_counter() - t_start, 1)})


def _loud(chunk, threshold=700):
    """True if a 16-bit PCM chunk has speech-level energy (RMS above the threshold)."""
    import array
    samples = array.array("h", chunk[: len(chunk) - len(chunk) % 2])
    if not samples:
        return False
    return (sum(x * x for x in samples[::4]) / len(samples[::4])) ** 0.5 > threshold


def _safe_args(args):
    out = dict(args)
    if "phone" in out:
        out["phone"] = tools.mask_phone(str(out["phone"]))
    if "member_name" in out:
        out["member_name"] = tools.mask_name(str(out["member_name"]))
    if "confirm_token" in out:
        out["confirm_token"] = "✓"
    return out


def _screen_result(name, result):
    """Booking results for the screen card: status and number only."""
    if isinstance(result, dict) and name in ("book_group_class", "book_private_session", "cancel_booking"):
        return {k: result[k] for k in ("status", "booking_id", "date", "session_date", "start_time", "price")
                if k in result}
    return None
