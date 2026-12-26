# Gangshan Voice Desk: Call the Sports Center and Book a Class by Talking

**English** | [中文](README.zh-TW.md)

> A voice help desk for the Gangshan Sports Center: callers ask about prices, rules and class spots in Mandarin, and can book a class in one short phone-like conversation, with every answer taken from the center's own data.

## Demo Video

[![Watch the demo video (3 min 6 s)](https://img.youtube.com/vi/LkjdeCKkIzA/hqdefault.jpg)](https://www.youtube.com/watch?v=LkjdeCKkIzA)

## Screenshots

**Real-time call mode.** The caller books a yoga class by voice. Live captions are in the middle. On the right are the tools the agent used (check spots → preview → booked after the caller said "yes") and the new booking (G26) in the table.

![Real-time call: booking a class by voice](images/screen-call.png)

**Push-to-talk mode.** One question, one spoken answer. The right panel shows what the system heard, how many seconds each step took, which model answered, and the rule sources (RAG).

![Push-to-talk mode with the timing panel](images/screen-classic.png)

<details>
<summary>Start screen of the call page</summary>

![Call page before the call](images/screen-idle.png)

</details>

## 1. The Problem and Who It Is For

| | |
|---|---|
| The situation | People phone the sports center to ask "How much is a swim for students?", "Can I bring my 5-year-old to the pool?" or "Is there still a spot in Saturday's aerial yoga?". The counter staff answer the same questions all day, and at busy times the line is engaged. |
| Who uses it | Members and visitors of the Gangshan Sports Center (my midterm project's center, demo data), often older people or parents who prefer to talk rather than type or read a long web page. |
| The problem today | Prices, rules and class lists are on different pages. Booking needs a phone call during opening hours or a counter visit. |
| My goal | A caller gets a correct, short spoken answer in about 2 seconds, and can book a class in one conversation of about one minute, with nothing invented. |
| Its strengths | It does not guess: prices and class spots come from the database through tools, rules come from the center's own documents (RAG). It reads the booking back and waits for "yes" before it saves. It can be interrupted like a real person. |

## 2. What It Does

- **Real-time call** (Gemini Live): talk freely, interrupt at any time, about 2 s from the end of your sentence to the first word of the answer.
- **Book and cancel by voice**: it reads back the class, date, time, name and phone digit by digit, and saves only after the caller confirms.
- **Answers from our own data**: 13 tools for prices, cost, plans, group-class spots, coach time slots, bookings, and a rule search over 7 rule documents.
- **Push-to-talk mode** with the school's models (NKUST iAI): ASR → agent → TTS, with a timing panel for each step.
- **Shows its work on screen**: live captions, each tool call and its result, and the latest bookings (names and phones masked).
- **Fallbacks**: if the school LLM is too slow, a backup model answers. If edge-tts fails, the school TTS speaks.

## 3. How It Works

### System architecture

![System architecture](images/architecture.png)

The **real-time call** streams the browser microphone (16 kHz PCM) over a WebSocket to my FastAPI server. `live.py` forwards it to the **Gemini Live API**, which listens, thinks and speaks in one model. When Gemini needs data it sends a tool call, my server runs our own tool, and the result goes back so Gemini can answer. The **push-to-talk** mode is a cascade: the school **Asr** model (Whisper large-v3-turbo) → text clean-up (OpenCC to Traditional Chinese, domain words, phone digits) → the midterm **agent** with tools and RAG on **Furen-large** → the answer rewritten for the ear → **edge-tts**. Both modes share the same tools, SQLite database and rule documents.

### Technologies and frameworks

| | What I used |
|---|---|
| Language | Python 3.13, JavaScript (browser audio) |
| Speech models and APIs | Gemini Live API (`gemini-3.8-live`, voice "Kore"); NKUST iAI `Asr` (Whisper large-v3-turbo) and `Speaker` (TTS backup); edge-tts (`zh-TW-HsiaoChenNeural`) |
| LLM, agent or RAG | NKUST iAI Furen-large through the OpenAI library (own tool loop, 13 tools); backup `gemini-3.1-flash-lite`; RAG with the NKUST Embedding model (cosine similarity, top-3, threshold 0.60) |
| User interface | Web page (HTML/CSS/JS, AudioWorklet) served by FastAPI; Gradio 6 for push-to-talk, mounted at `/classic` |
| Other libraries and tools | google-genai SDK, FastAPI + uvicorn (WebSocket), SQLite, OpenCC, python-dotenv, pytest, FFmpeg (test audio) |
| Where it runs | My laptop (Windows 11, no GPU needed; the models run in the cloud) |

### The hardest part

Making the real-time voice model use **our own data** instead of guessing. A speech-to-speech model like Gemini Live talks very naturally, but on its own it invents prices and class times. I connected my 13 midterm tools to it with function calling, so the model must call a tool and wait for the result before it answers. Then I had to fix several problems one by one:
- The Live API only worked with `api_version="v1alpha"`.
- The receive stream ends after every turn, so I had to wrap it in an outer loop, or the call went silent after the first tool call.
- Captions came back in Simplified Chinese, so I run them through OpenCC.
- For safety, a booking is a two-step tool (preview → confirm token). The spoken prompt tells the model to read the phone number back digit by digit and to wait for the caller's "yes".

## 4. Results

- **What works well**:
  - Real-time answers about prices, class spots and pool rules were correct in my tests. Each answer was checked against `services.csv` and the rule files; for example, a student swim is 80 NT$, and children under 10 need an adult.
  - A full voice booking works: check spots → read back → "yes" → booking saved and shown in the table.
  - The 94 unit tests pass (tools, dates, voice text clean-up).
- **What does not work yet, and why**:
  - Homophone names can be misheard (王曉明 vs 王小明). The agent spells the name back, but the caller must correct it.
  - Gemini's own captions sometimes mix in an English word.
  - The school Furen-large model is sometimes very slow (once 81 s), so push-to-talk switches to the backup model after 15 s.
  - The real-time mode needs a Gemini API key, and it runs only on localhost, because browsers allow the microphone only on localhost or HTTPS.
- **Speed**:
  - Real-time call: **about 1.1–2.6 s** from the end of speech to the first sound of the answer, tool call included (measured on the page).
  - Push-to-talk: ASR 0.3–1.0 s, edge-tts 1.2–2.5 s. The LLM takes 6–10 s per question with the backup model, and 10–80 s with the school model.
- **What I would add next**: an English answer mode for foreign visitors, a phone-line connection (SIP), and an evaluation set of recorded questions to measure word errors and tool accuracy for the voice modes.

## 5. How to Run It

1. Install the packages (Python 3.11+): `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and put your own keys in it:
   - `API_KEY` for NKUST iAI, used by push-to-talk, ASR and RAG.
   - `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey), used by the real-time call and the backup model.
   - **Never upload `.env`.**
3. Run: `python server.py`, then open **http://127.0.0.1:8000** (real-time call) or **http://127.0.0.1:8000/classic** (push-to-talk).
   - Only push-to-talk: `python app.py`.

Notes:
- Use Chrome or Edge with a microphone and allow microphone access. Headphones help, so the agent does not hear itself.
- The database `center.db` is rebuilt from `data/*.csv` at every start. The RAG index `rag_index.json` is built the first time.
- Tests: `pytest -q tests/test_tools.py tests/test_dates.py tests/test_voice.py`

## 6. AI Tools Used

- **Claude Code** (Anthropic): helped me plan the project, write and debug the code (the Gemini Live bridge, the web page and the voice clean-up), test it, and draft this README.

## 7. References and Credits

- **Papers, articles and tutorials**:
  - [Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)](https://arxiv.org/abs/2212.04356)
  - [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG)](https://arxiv.org/abs/2005.11401)
  - Course guide: [dr-chenglung/term-project-guide](https://github.com/dr-chenglung/term-project-guide)
- **Documentation**:
  - [Gemini Live API](https://ai.google.dev/gemini-api/docs/live), [Live API tool use](https://ai.google.dev/gemini-api/docs/live-tools)
  - [Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai), [google-genai SDK](https://github.com/googleapis/python-genai)
  - [FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/), [Gradio](https://www.gradio.app/docs)
  - [MDN AudioWorklet](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorklet)
- **Models and services**: NKUST iAI (Furen-large, Asr, Speaker, Embedding); Google Gemini (`gemini-3.8-live`, `gemini-3.1-flash-lite`); Microsoft Edge read-aloud voices through [edge-tts](https://github.com/rany2/edge-tts).
- **Data**: made up by me for my midterm project. The center name is real, but all prices, classes, coaches, bookings, names and phone numbers are fake demo data.
- **Voices**: the agent's voices are **synthetic** (Gemini "Kore" in the real-time mode, edge-tts zh-TW-HsiaoChenNeural in push-to-talk). The test caller audio in my tests was also made with edge-tts. In the demo video, the caller talking to the desk and the English narration are **my own voice**.
- **Images and icons**: the screenshots and the architecture diagram are my own; the icons are emoji.
- **Code from others**:
  - My own midterm project (agent, tools, RAG, database) is the base.
  - [OpenCC](https://github.com/yichen0831/opencc-python) does Simplified → Traditional Chinese.
  - No other code was copied.
