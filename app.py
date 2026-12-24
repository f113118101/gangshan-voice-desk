"""Gangshan Sports Center Voice Desk (岡山運動中心語音客服): Gradio app.

Run: python app.py   then open http://127.0.0.1:7860
Voice turn: microphone -> ASR (NKUST iAI Asr + OpenCC) -> agent (Furen-large, tools + RAG) -> TTS (edge-tts).
"""
import inspect
import tempfile
import time
from pathlib import Path

import gradio as gr

import agent
import db
import prompts
import tools
import voice

AUDIO_DIR = Path(tempfile.gettempdir()) / "gangshan_voice_desk"
AUDIO_DIR.mkdir(exist_ok=True)

GREETING = prompts.OPENING_LINE
VOICE_HINT = "（客人是用語音提問：請用口語回答，兩三句就好，不要用表格；要確認的姓名、電話、日期時間請完整念出來。）"

EXAMPLES = [
    "游泳池可以帶 5 歲的小孩嗎？",
    "學生游泳一次多少錢？",
    "平日晚上 6 點租羽球場 2 小時多少？",
    "這週六的空中瑜珈還有名額嗎？",
    "我想預約明天下午的私人教練",
    "幫我查預約，電話 0912345678",
]

CSS = """
.gradio-container {max-width: 1280px !important; margin: auto;}
#hero {background: linear-gradient(120deg, #0f4c81 0%, #1b7fbd 55%, #31b7c9 100%); color: white;
       border-radius: 18px; padding: 22px 28px; margin-bottom: 6px;}
#hero h1 {color: white; margin: 0 0 4px 0; font-size: 1.9em;}
#hero p {color: #e6f4ff; margin: 0;}
#mic-card {border: 2px solid #1b7fbd !important; border-radius: 16px; padding: 6px; gap: 6px; box-shadow: none !important;}
#mic-card > div, #mic-card .block {border: none !important; box-shadow: none !important; background: transparent;}
#mic, #reply-audio {border: 1px solid #d6e4ef !important; border-radius: 12px !important;}
#chat {border-radius: 16px;}
.panel-title {font-weight: 700; font-size: 1.05em; margin-top: 4px;}
#ex-row button {border-radius: 999px !important; font-size: 0.9em;}
footer {display: none !important;}
"""

HERO = """<div id="hero">
<h1>🎙️ 岡山運動中心 語音客服</h1>
<p>一問一答模式（學校 iAI：Whisper → Furen-large → 語音）。用說的就好：問價格、場館規則、團課名額，或直接預約課程。</p>
<p style="margin-top:8px"><a href="/" style="color:white;font-weight:700">⚡ 切換到即時通話模式 →</a></p>
</div>"""


def _chatbot(**kwargs):
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:  # Gradio 5 needs type="messages"
        kwargs["type"] = "messages"
    return gr.Chatbot(**kwargs)


def timing_text(trace, asr=None, tts=None, total=None, model=None):
    """Seconds for each stage: ASR, every LLM / tool step, TTS."""
    lines = ["| 階段 | 內容 | 秒 |", "|---|---|---|"]
    if asr is not None:
        lines.append(f"| 🎤 語音辨識 | Asr (Whisper) | {asr:.2f} |")
    seen = set()
    for t in trace or []:
        if "llm_sec" not in t:
            continue
        if t["step"] not in seen:
            what = "呼叫 " + t["tool"] if t.get("tool") else "寫回答"
            lines.append(f"| 🧠 模型第 {t['step']} 步 | {what} | {t['llm_sec']:.2f} |")
            seen.add(t["step"])
        if "tool_sec" in t:
            lines.append(f"| 🔧 工具 | `{t['tool']}` | {t['tool_sec']:.3f} |")
    if tts is not None:
        lines.append(f"| 🔊 語音合成 | {tts[1] or '失敗'} | {tts[0]:.2f} |")
    if total is not None:
        lines.append(f"\n**這一輪總共 {total:.1f} 秒**")
    if model:
        backup = model != agent.MODEL_NAME
        lines.append(f"\n🧠 回答模型：`{model}`" + ("（學校模型逾時，自動改用備援模型）" if backup else ""))
    src = rule_sources(trace or [])
    if src:
        lines.append("\n**📚 規章出處（RAG）**\n" + src)
    return "\n".join(lines) if len(lines) > 2 else ""


def rule_sources(trace):
    lines = []
    for t in trace:
        res = t.get("result")
        if t.get("tool") != "search_rules" or not isinstance(res, dict):
            continue
        if not res.get("found"):
            lines.append(f"- 「{(t.get('args') or {}).get('query', '')}」：找不到相符規章")
        for r in res.get("results", []):
            lines.append(f"- `{r['doc']}`／{r['section']}（相似度 {r['score']:.2f}）")
    return "\n".join(lines)


def booking_tables():
    groups = db.query("SELECT e.id, g.name, e.session_date, e.status, e.member_name, e.phone, e.created_at "
                      "FROM group_enrollments e JOIN group_classes g ON g.class_id = e.class_id "
                      "ORDER BY e.id DESC LIMIT 30")
    privates = db.query("SELECT b.id, c.name AS coach, b.date, b.start_time, b.status, b.member_name, b.phone, "
                        "b.created_at FROM private_bookings b JOIN coaches c ON c.coach_id = b.coach_id "
                        "ORDER BY b.id DESC LIMIT 30")
    g_rows = [[r["id"], r["name"], r["session_date"], r["status"], tools.mask_name(r["member_name"]),
               tools.mask_phone(r["phone"]), r["created_at"]] for r in groups]
    p_rows = [[r["id"], r["coach"], r["date"], r["start_time"], r["status"], tools.mask_name(r["member_name"]),
               tools.mask_phone(r["phone"]), r["created_at"]] for r in privates]
    return g_rows, p_rows


def run_turn(user_text, chat_history, llm_history, speak, from_voice, asr_info=None):
    """One turn (generator). Yields (chat, llm_history, trace, timing, reply_audio, heard)."""
    t0 = time.perf_counter()
    asr_sec = asr_info[2] if asr_info else None
    heard = f"**辨識結果：** {asr_info[0]}\n\n<small>Whisper 原始輸出：{asr_info[1]}</small>" if asr_info else ""
    shown = f"🎤 {user_text}" if from_voice else user_text
    bot = {"role": "assistant", "content": "⏳ 思考中…"}
    chat_history = chat_history + [{"role": "user", "content": shown}, bot]
    trace, reply = [], ""
    yield chat_history, llm_history, [], timing_text([], asr_sec), None, heard

    answer = ""
    message = user_text + ("\n" + VOICE_HINT if from_voice else "")
    for ev in agent.run_agent_stream(message, llm_history):
        kind = ev[0]
        if kind == "status":
            bot["content"] = f"⏳ {ev[1]}"
        elif kind == "trace":
            trace = ev[1]
        elif kind == "delta":
            answer += ev[1]
            bot["content"] = answer.lstrip()
        elif kind == "reset":
            answer = ""
            bot["content"] = "⏳ 思考中…"
        elif kind == "done":
            _, reply, trace, llm_history = ev
            bot["content"] = reply
            break
        yield chat_history, llm_history, trace, timing_text(trace, asr_sec), None, heard

    audio, tts = None, None
    if speak and reply:
        bot["content"] = reply + "\n\n🔊 *正在產生語音…*"
        yield chat_history, llm_history, trace, timing_text(trace, asr_sec), None, heard
        path, sec, engine = voice.synthesize(reply, str(AUDIO_DIR))
        bot["content"] = reply
        audio, tts = path, (sec, engine)
    yield (chat_history, llm_history, trace or [{"note": "no tool called"}],
           timing_text(trace, asr_sec, tts, time.perf_counter() - t0, agent.last_model), audio, heard)


def on_voice(audio_path, chat_history, llm_history, speak):
    if not audio_path:
        return
    try:
        text, raw, sec = voice.transcribe(audio_path)
    except voice.VoiceError as e:
        chat_history = chat_history + [{"role": "assistant", "content": f"⚠️ {e}"}]
        yield chat_history, llm_history, gr.update(), gr.update(), None, "", None
        return
    if not text:
        chat_history = chat_history + [{"role": "assistant", "content": "⚠️ 沒有聽清楚，請靠近麥克風再說一次。"}]
        yield chat_history, llm_history, gr.update(), gr.update(), None, f"Whisper 原始輸出：{raw or '（空白）'}", None
        return
    for out in run_turn(text, chat_history, llm_history, speak, True, (text, raw, sec)):
        yield (*out, None)  # clears the microphone for the next question


def on_text(user_text, chat_history, llm_history, speak):
    user_text = (user_text or "").strip()
    if not user_text:
        return
    for out in run_turn(user_text, chat_history, llm_history, speak, False):
        yield ("", *out)


def _example_handler(question):
    def handler(chat_history, llm_history, speak):
        yield from on_text(question, chat_history, llm_history, speak)
    return handler


def clear():
    return [{"role": "assistant", "content": GREETING}], [], [], "", None, ""


def build_ui():
    with gr.Blocks(title="岡山運動中心 語音客服") as demo:
        gr.HTML(HERO)
        llm_history = gr.State([])
        with gr.Tabs():
            with gr.Tab("🎙️ 語音客服"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        chatbot = _chatbot(value=[{"role": "assistant", "content": GREETING}], height=470,
                                           label="對話", elem_id="chat")
                        with gr.Group(elem_id="mic-card"):
                            mic = gr.Audio(sources=["microphone"], type="filepath", elem_id="mic",
                                           label="① 按下錄音說出問題，說完按停止，就會自動送出")
                            reply_audio = gr.Audio(label="② 客服的語音回答（自動播放）", autoplay=True,
                                                   interactive=False, elem_id="reply-audio")
                        with gr.Row():
                            msg = gr.Textbox(placeholder="也可以打字：例如 週六早上租羽球場 2 小時多少錢？",
                                             show_label=False, scale=5, elem_id="msg-box")
                            send = gr.Button("送出", variant="primary", scale=1)
                        with gr.Row(elem_id="ex-row"):
                            example_buttons = [gr.Button(q, size="sm") for q in EXAMPLES]
                        with gr.Row():
                            speak = gr.Checkbox(value=True, label="🔊 用語音念出回答")
                            clear_btn = gr.Button("🧹 清除對話", size="sm")
                    with gr.Column(scale=2):
                        gr.Markdown("<div class='panel-title'>🎧 聽到了什麼</div>")
                        heard = gr.Markdown("", elem_id="heard")
                        gr.Markdown("<div class='panel-title'>⏱️ 每個階段花多少時間</div>")
                        timing = gr.Markdown("", elem_id="timing")
                        trace_view = gr.JSON(label="🔧 工具軌跡（tool / args / result）", value=[], open=False,
                                             elem_id="trace")

                turn_outputs = [chatbot, llm_history, trace_view, timing, reply_audio, heard]
                mic.stop_recording(on_voice, [mic, chatbot, llm_history, speak], turn_outputs + [mic])
                send.click(on_text, [msg, chatbot, llm_history, speak], [msg] + turn_outputs)
                msg.submit(on_text, [msg, chatbot, llm_history, speak], [msg] + turn_outputs)
                for btn, q in zip(example_buttons, EXAMPLES):
                    btn.click(_example_handler(q), [chatbot, llm_history, speak], [msg] + turn_outputs)
                clear_btn.click(clear, None, [chatbot, llm_history, trace_view, timing, reply_audio, heard])

            with gr.Tab("📋 預約紀錄（櫃台檢視）"):
                gr.Markdown("唯讀檢視資料庫最新資料（姓名、電話已遮罩）。用語音完成預約後，按「重新整理」就會看到。")
                refresh = gr.Button("🔄 重新整理")
                gr.Markdown("**團體課報名 / 候補**")
                g_table = gr.Dataframe(headers=["預約編號", "課程", "上課日", "狀態", "姓名", "電話", "建立時間"],
                                       interactive=False, wrap=True)
                gr.Markdown("**私人教練預約**")
                p_table = gr.Dataframe(headers=["預約編號", "教練", "日期", "時間", "狀態", "姓名", "電話", "建立時間"],
                                       interactive=False, wrap=True)
                refresh.click(booking_tables, None, [g_table, p_table])
                demo.load(booking_tables, None, [g_table, p_table])
    return demo


def detect_mode_at_startup():
    if not agent.API_KEY or agent.TOOL_MODE != "auto":
        return
    try:
        print(f"TOOL_MODE=auto -> detected: {agent.get_tool_mode()}")
    except agent.LLMError as e:
        print(f"TOOL_MODE detection failed, will retry on first question: {e}")


THEME = gr.themes.Soft(primary_hue="sky", secondary_hue="cyan", radius_size="lg")

if __name__ == "__main__":
    db.init_db()
    detect_mode_at_startup()
    build_ui().launch(theme=THEME, css=CSS, allowed_paths=[str(AUDIO_DIR)])
