# 岡山運動中心 語音客服：用講的就能查價格、訂課程

[English](README.md) | **中文**

> 岡山運動中心的語音客服：客人用國語問票價、場館規定、團課名額，也可以像打電話一樣講一分鐘就把課訂好。每個回答都來自中心自己的資料，不會亂編。

## 示範影片

[![觀看示範影片（3 分 6 秒）](https://img.youtube.com/vi/LkjdeCKkIzA/hqdefault.jpg)](https://www.youtube.com/watch?v=LkjdeCKkIzA)

## 畫面截圖

**即時通話模式**：用語音預約空中瑜珈。中間是即時字幕，右邊是客服用了哪些工具（查名額 → 預覽 → 客人說「對」之後才完成預約），以及剛新增的預約 G26。

![即時通話：用語音預約課程](images/screen-call.png)

**一問一答模式**：問一句、答一句並念出來。右邊顯示系統聽到什麼、每個階段花幾秒、是哪個模型回答的、規章出處（RAG）。

![一問一答模式與計時面板](images/screen-classic.png)

## 1. 要解決什麼問題、給誰用

| | |
|---|---|
| 使用情境 | 很多人會打電話問「學生游泳一次多少錢？」「可以帶五歲小孩去游泳池嗎？」「禮拜六空中瑜珈還有名額嗎？」，櫃台每天一直回答一樣的問題，忙的時候電話還會打不進來。 |
| 誰會用 | 岡山運動中心的會員和民眾（就是我期中專案的那個運動中心，資料是示範用），特別是比較習慣用講的、不想打字或看長長網頁的長輩和家長。 |
| 現在的問題 | 價格、規定、課表分散在不同頁面；要預約只能營業時間打電話或到櫃台。 |
| 我的目標 | 客人講完話大約 2 秒就聽到正確又簡短的回答；一通大約一分鐘的對話就能把課訂好，而且不亂編。 |
| 系統的優點 | 不用猜：價格和名額是用工具查資料庫，規定是查中心自己的文件（RAG）；預約前會把內容念一次給客人確認，客人說「對」才存；而且可以隨時插話打斷，像真人一樣。 |

## 2. 功能

- **即時通話**（Gemini Live）：自然對話、可以隨時打斷，講完到客服開口大約 2 秒。
- **用語音預約和取消**：會把課程、日期、時間、姓名念出來，電話一個數字一個數字念，客人確認才存。
- **答案來自我們自己的資料**：13 個工具（票價、算費用、方案比較、團課名額、教練時段、預約），加上 7 份規章文件的 RAG 搜尋。
- **一問一答模式**：用學校 iAI 的模型做 ASR → Agent → TTS，每個階段花多少秒都顯示出來。
- **畫面上看得到它在做什麼**：即時字幕、每次工具呼叫和結果、最新預約（姓名電話已遮罩）。
- **備援**：學校 LLM 太慢會自動改用備援模型；edge-tts 失敗就改用學校的 TTS。

## 3. 怎麼做的

### 系統架構

![系統架構](images/architecture.png)

**即時通話**：瀏覽器麥克風（16 kHz PCM）透過 WebSocket 傳到我的 FastAPI 伺服器，`live.py` 再轉給 **Gemini Live API**，它一個模型就能聽、想、說。Gemini 需要資料時會送出工具呼叫，由我的伺服器執行我們自己的工具，把結果傳回去讓它回答。**一問一答**是串接式：學校 **Asr**（Whisper large-v3-turbo）→ 文字整理（OpenCC 轉繁體、場館用詞、電話數字）→ 期中做的 **Agent**（工具 + RAG，Furen-large）→ 把答案改成適合用聽的 → **edge-tts** 念出來。兩種模式共用同一套工具、SQLite 資料庫和規章文件。

### 使用的技術

| | 用了什麼 |
|---|---|
| 程式語言 | Python 3.13、JavaScript（瀏覽器音訊） |
| 語音模型與 API | Gemini Live API（`gemini-3.8-live`，聲音 Kore）；學校 iAI `Asr`（Whisper large-v3-turbo）、`Speaker`（TTS 備援）；edge-tts（`zh-TW-HsiaoChenNeural`） |
| LLM、Agent、RAG | 學校 iAI Furen-large（OpenAI 套件，自己寫的工具迴圈，13 個工具）；備援 `gemini-3.1-flash-lite`；RAG 用學校 Embedding 模型（餘弦相似度、取前 3、門檻 0.60） |
| 使用者介面 | FastAPI 提供的網頁（HTML/CSS/JS、AudioWorklet）；一問一答用 Gradio 6，掛在 `/classic` |
| 其他套件與工具 | google-genai SDK、FastAPI + uvicorn（WebSocket）、SQLite、OpenCC、python-dotenv、pytest、FFmpeg（做測試音檔） |
| 在哪裡執行 | 我的筆電（Windows 11，不需要 GPU，模型都在雲端） |

### 最難的地方

最難的是讓即時語音模型**用我們自己的資料**回答，而不是自己猜。像 Gemini Live 這種語音對語音的模型講話很自然，可是單獨用的話它會亂講價格和上課時間。我把期中的 13 個工具用 function calling 接上去，讓它一定要先呼叫工具、等結果回來才能回答。接著還要一個一個解決問題：
- Live API 要用 `api_version="v1alpha"` 才連得上。
- 它的接收串流每一輪講完就會結束，要在外面再包一層迴圈，不然呼叫完工具之後就沒聲音了。
- 字幕回來是簡體字，要用 OpenCC 轉繁體。
- 為了安全，預約做成兩步（預覽 → 確認碼），語音提示也要求它電話一個數字一個數字念回去、等客人說「對」才送出。

## 4. 成果

- **做得好的地方**：
  - 即時通話問票價、團課名額、游泳池規定，我的測試都答對。我逐一對照 `services.csv` 和規章檔，例如學生游泳單次 80 元、10 歲以下要成人陪同。
  - 完整語音預約可以跑完：查名額 → 念回確認 → 說「對」→ 存檔並顯示在表格。
  - 94 個單元測試全部通過（工具、日期、語音文字整理）。
- **還做不好的地方和原因**：
  - 同音的名字會聽錯（王曉明 / 王小明），客服會念回姓名，但要客人自己更正。
  - Gemini 自己產生的字幕偶爾會夾一個英文字。
  - 學校 Furen-large 有時很慢（有一次 81 秒），所以一問一答等 15 秒沒回應就改用備援模型。
  - 即時模式需要 Gemini API key，而且瀏覽器只在 localhost 或 HTTPS 開放麥克風，所以目前只在本機跑。
- **速度**：
  - 即時通話：講完到聽到回答**大約 1.1～2.6 秒**（包含查工具，在網頁上實測）。
  - 一問一答：ASR 0.3～1.0 秒，edge-tts 1.2～2.5 秒。LLM 用備援模型每題 6～10 秒，用學校模型 10～80 秒不等。
- **下一步想加的**：英文回答模式（外國遊客）、接上真正的電話線路（SIP）、做一組錄音問題集來量語音模式的辨識錯誤率和工具正確率。

## 5. 怎麼執行

1. 安裝套件（Python 3.11 以上）：`pip install -r requirements.txt`
2. 複製 `.env.example` 成 `.env`，填入自己的 key：
   - `API_KEY` 是學校 iAI 的，一問一答、ASR、RAG 會用到。
   - `GEMINI_API_KEY` 從 [Google AI Studio](https://aistudio.google.com/apikey) 申請，即時通話和備援模型會用到。
   - **`.env` 絕對不要上傳。**
3. 執行：`python server.py`，打開 **http://127.0.0.1:8000**（即時通話）或 **http://127.0.0.1:8000/classic**（一問一答）。
   - 只要一問一答的話：`python app.py`。

注意：
- 用 Chrome 或 Edge，要有麥克風並允許使用。戴耳機比較好，客服才不會聽到自己的聲音。
- `center.db` 每次啟動都會從 `data/*.csv` 重建；`rag_index.json` 第一次執行時會自動建立。
- 測試：`pytest -q tests/test_tools.py tests/test_dates.py tests/test_voice.py`

## 6. 使用的 AI 工具

- **Claude Code**（Anthropic）：協助我規劃專案、寫程式和除錯（Gemini Live 串接、網頁、語音文字整理）、測試，以及起草這份 README。

## 7. 參考資料與來源

- **論文、文章、教學**：
  - [Whisper 論文](https://arxiv.org/abs/2212.04356)
  - [RAG 論文](https://arxiv.org/abs/2005.11401)
  - 課程說明 [dr-chenglung/term-project-guide](https://github.com/dr-chenglung/term-project-guide)
- **文件**：
  - [Gemini Live API](https://ai.google.dev/gemini-api/docs/live)、[Live API 工具使用](https://ai.google.dev/gemini-api/docs/live-tools)
  - [Gemini OpenAI 相容介面](https://ai.google.dev/gemini-api/docs/openai)、[google-genai SDK](https://github.com/googleapis/python-genai)
  - [FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/)、[Gradio](https://www.gradio.app/docs)
  - [MDN AudioWorklet](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorklet)
- **模型與服務**：學校 iAI（Furen-large、Asr、Speaker、Embedding）；Google Gemini（`gemini-3.8-live`、`gemini-3.1-flash-lite`）；[edge-tts](https://github.com/rany2/edge-tts)。
- **資料**：我期中專案自己編的。中心名稱是真的，但價格、課程、教練、預約、姓名、電話全部是假的示範資料。
- **聲音**：客服的聲音是**合成語音**（即時模式是 Gemini Kore，一問一答是 edge-tts zh-TW-HsiaoChenNeural）；我測試用的客人語音也是 edge-tts 產生的。示範影片裡跟客服對話的客人和英文旁白，都是**我自己的聲音**。
- **圖片與圖示**：截圖和架構圖是我自己做的，圖示用 emoji。
- **別人的程式碼**：
  - 以我自己的期中專案（Agent、工具、RAG、資料庫）為基礎。
  - [OpenCC](https://github.com/yichen0831/opencc-python) 用來做簡轉繁。
  - 沒有複製其他程式碼。
