// Real-time call page: microphone -> WebSocket -> server -> Gemini Live, and the spoken answer back.
const $ = (id) => document.getElementById(id);
const TOOL_ZH = {
  get_center_info: "查詢場館資訊", search_services: "查詢票價與服務", calculate_cost: "計算費用",
  compare_plans: "比較方案", list_group_classes: "查詢團課名額", find_private_slots: "查詢教練時段",
  book_group_class: "預約團體課", book_private_session: "預約私人教練", cancel_booking: "取消預約",
  find_my_bookings: "查詢我的預約", get_booking: "查詢預約編號", search_rules: "查詢場館規章（RAG）",
  transfer_to_human: "轉接真人客服",
};

const ICON_PHONE = '<svg viewBox="0 0 24 24"><path d="M6.6 10.8a15.1 15.1 0 0 0 6.6 6.6l2.2-2.2c.3-.3.7-.4 1-.2 1.1.4 2.3.6 3.6.6.6 0 1 .4 1 1V20c0 .6-.4 1-1 1A17 17 0 0 1 3 4c0-.6.4-1 1-1h3.5c.6 0 1 .4 1 1 0 1.3.2 2.5.6 3.6.1.3 0 .7-.2 1l-2.3 2.2z"/></svg>';
const ICON_STOP = '<svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
let pendingQuestion = null;  // a question typed or clicked before the call was connected
let pendingLabel = "您";      // how that question is labelled in the captions
let textOnly = false;         // true when the microphone cannot be used (typing mode)
let micProblem = "";          // why the microphone cannot be used, in words the caller can act on

// Explain why the browser gave no microphone, and what to do about it
function micHelp(e) {
  if (!navigator.mediaDevices || !window.isSecureContext)
    return "這個網址不能用麥克風：請用 http://127.0.0.1:8000 或 http://localhost:8000 開啟";
  if (e && e.name === "NotAllowedError")
    return "麥克風被瀏覽器封鎖了：點網址列左邊的圖示 →「麥克風」改成允許，再重新整理。Claude 內建的瀏覽器窗格不能用麥克風，請用 Chrome 或 Edge 開啟";
  if (e && (e.name === "NotFoundError" || e.name === "OverconstrainedError"))
    return "找不到麥克風：請確認麥克風或耳機有接上，並在 Windows 設定 → 隱私權 → 麥克風 允許瀏覽器使用";
  if (e && e.name === "NotReadableError")
    return "麥克風正在被其他程式使用（例如 Teams、Discord），請先關掉再試";
  return `麥克風無法使用（${e && e.name ? e.name : "未知原因"}）`;
}
let ws = null, micCtx = null, micStream = null, worklet = null, playCtx = null;
let playHead = 0, sources = [], callStart = 0, timer = null;
let userBubble = null, botBubble = null, lastSpeaker = null;

function setStatus(main, sub) { $("call-status").textContent = main; if (sub !== undefined) $("call-sub").textContent = sub; }

function bubble(kind, label) {
  const box = $("transcript");
  const empty = box.querySelector(".empty");
  if (empty) empty.remove();
  const el = document.createElement("div");
  el.className = `msg ${kind}`;
  if (label) el.innerHTML = `<span class="who">${label}</span><span class="txt"></span>`;
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return el;
}
function addText(el, text) {
  const t = el.querySelector(".txt") || el;
  t.textContent += text;
  $("transcript").scrollTop = $("transcript").scrollHeight;
}
function note(text, warn = false) { const el = bubble("note"); el.textContent = text; if (warn) el.classList.add("warn"); }

// ---------- audio out: 24 kHz PCM chunks played back to back ----------
function playPcm(buf) {
  if (!playCtx) return;
  const pcm = new Int16Array(buf);
  const audio = playCtx.createBuffer(1, pcm.length, 24000);
  const ch = audio.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const src = playCtx.createBufferSource();
  src.buffer = audio;
  src.connect(playCtx.destination);
  const now = playCtx.currentTime;
  playHead = Math.max(playHead, now + 0.03);
  src.start(playHead);
  playHead += audio.duration;
  sources.push(src);
  src.onended = () => { sources = sources.filter((s) => s !== src); if (!sources.length) speaking(false); };
  speaking(true);
}
function stopPlayback() {
  sources.forEach((s) => { try { s.stop(); } catch (e) {} });
  sources = []; playHead = 0; speaking(false);
}
function speaking(on) {
  document.querySelector(".orb-wrap").classList.toggle("speaking", on);
  if (ws) setStatus(on ? "客服說話中…（可以直接插話）" : (textOnly ? "已接通（打字模式）" : "正在聽您說…"), "");
}

// ---------- call control ----------
async function startCall() {
  // The microphone is optional: without it the call still works by typing, and the agent still answers by voice.
  textOnly = false; micProblem = "";
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (e) { micStream = null; textOnly = true; micProblem = micHelp(e); }
  playCtx = new AudioContext({ sampleRate: 24000 });
  if (micStream) {
    micCtx = new AudioContext({ sampleRate: 16000 });
    await micCtx.audioWorklet.addModule("/static/pcm-worklet.js");
    const src = micCtx.createMediaStreamSource(micStream);
    worklet = new AudioWorkletNode(micCtx, "pcm-capture");
    src.connect(worklet);
  }

  const greet = pendingQuestion ? "0" : "1";  // starting with a question: answer it, no greeting first
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live?greet=${greet}`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => setStatus("接通中…", "");
  ws.onmessage = (ev) => (typeof ev.data === "string" ? onEvent(JSON.parse(ev.data)) : playPcm(ev.data));
  ws.onclose = () => endCall(false);
  if (micStream) worklet.port.onmessage = (e) => {
    if (e.data.pcm && ws && ws.readyState === 1) ws.send(e.data.pcm);
    if (e.data.level !== undefined) ringLevel(e.data.level);
  };

  $("call-btn").classList.add("live");
  $("orb-icon").innerHTML = ICON_STOP;
  document.querySelector(".orb-wrap").classList.add("live-on");
  callStart = Date.now();
  timer = setInterval(() => {
    const s = Math.floor((Date.now() - callStart) / 1000);
    $("time-badge").textContent = `通話 ${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  }, 500);
  note("—— 通話開始 ——");
  if (textOnly) note(`🎤 ${micProblem}。現在先用打字模式，客服一樣會用語音回答。`, true);
}

function endCall(sendHangup = true) {
  pendingQuestion = null;
  if (!ws && !micStream) return;
  worklet = null;
  if (sendHangup && ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "hangup" }));
  try { ws && ws.close(); } catch (e) {}
  ws = null;
  stopPlayback();
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  micStream = null;
  [micCtx, playCtx].forEach((c) => c && c.close());
  micCtx = playCtx = null;
  clearInterval(timer);
  $("call-btn").classList.remove("live");
  $("orb-icon").innerHTML = ICON_PHONE;
  document.querySelector(".orb-wrap").classList.remove("live-on", "speaking");
  setStatus("通話已結束", "點一下可以再撥一次");
  note("—— 通話結束 ——");
  userBubble = botBubble = null;
}

function ringLevel(level) {
  const scale = 1 + Math.min(level * 9, 0.9);
  document.querySelectorAll(".ring").forEach((r, i) => {
    if (!document.querySelector(".orb-wrap").classList.contains("speaking")) r.style.transform = `scale(${1 + (scale - 1) * (1 + i * 0.45)})`;
  });
}

// ---------- events from the server ----------
function onEvent(e) {
  switch (e.type) {
    case "ready":
      if (textOnly) setStatus("已接通（打字模式）", "麥克風無法使用，請在右邊打字，客服會用語音回答");
      else setStatus("正在聽您說…", "說完稍停一下，客服就會回答");
      if (pendingQuestion) { sendText(pendingQuestion, pendingLabel); pendingQuestion = null; }
      break;
    case "user_text":
      if (lastSpeaker !== "user" || !userBubble) { userBubble = bubble("user", "您"); lastSpeaker = "user"; }
      addText(userBubble, e.text);
      break;
    case "bot_text":
      if (lastSpeaker !== "bot" || !botBubble) { botBubble = bubble("bot", "客服"); lastSpeaker = "bot"; }
      addText(botBubble, e.text);
      break;
    case "interrupted": {
      // Mark the reply only if the caller really cut it off (its audio was still playing)
      const wasPlaying = sources.length > 0;
      stopPlayback();
      if (wasPlaying && botBubble && !botBubble.dataset.cut) {
        addText(botBubble, " …（被打斷）");
        botBubble.dataset.cut = "1";
      }
      lastSpeaker = null;
      break;
    }
    case "turn_complete":
      lastSpeaker = null;
      break;
    case "latency":
      $("lat-badge").textContent = `回應速度 ${e.sec.toFixed(1)} 秒`;
      $("lat-badge").classList.add("good");
      break;
    case "tool_start":
      toolCard(e.name, e.args, null);
      break;
    case "tool_end":
      toolCard(e.name, null, e);
      if (["book_group_class", "book_private_session", "cancel_booking"].includes(e.name)) loadBookings(true);
      break;
    case "error":
      note(`⚠️ ${e.text}`);
      break;
    case "ended":
      break;
  }
}

function toolCard(name, args, end) {
  const box = $("tools");
  const empty = box.querySelector(".empty");
  if (empty) empty.remove();
  if (!end) {
    const el = document.createElement("div");
    el.className = "tool running";
    el.dataset.name = name;
    el.innerHTML = `<div class="t-name">⏳ ${TOOL_ZH[name] || name}</div><div class="t-meta"></div>`;
    el.querySelector(".t-meta").textContent = Object.entries(args || {}).map(([k, v]) => `${k}: ${v}`).join(" · ");
    box.prepend(el);
    return;
  }
  const el = box.querySelector(`.tool.running[data-name="${name}"]`);
  if (!el) return;
  el.classList.remove("running");
  const status = end.result && end.result.status;
  if (status === "booked" || status === "cancelled" || status === "enrolled") el.classList.add("booked");
  const label = status === "preview" ? "（預覽，等客人確認）" : status ? `（${status}）` : "";
  el.querySelector(".t-name").textContent = `✅ ${TOOL_ZH[name] || name} ${label}`;
  el.querySelector(".t-meta").textContent += `  →  ${end.summary || ""}  · ${end.sec}s`;
}

const ST_ZH = { enrolled: "已報名", waitlist: "候補中", cancelled: "已取消", booked: "已預約" };
async function loadBookings(fresh = false) {
  try {
    const r = await (await fetch("/api/bookings")).json();
    // Group classes and private coach sessions together, newest booking first (so a new private session shows too)
    const rows = [...r.group.map((g) => ({ id: `G${g[0]}`, n: g[0], kind: "團課", what: g[1], when: g[2], st: g[3], who: g[4], at: g[6] || "" })),
                  ...r.private.map((p) => ({ id: `P${p[0]}`, n: p[0], kind: "教練", what: p[1], when: `${p[2]} ${p[3]}`, st: p[4], who: p[5], at: p[7] || "" }))]
      .sort((a, b) => (b.at.localeCompare(a.at)) || (b.n - a.n))
      .slice(0, 8);
    $("bookings").innerHTML = `<table><tr><th>編號</th><th>內容</th><th>時間</th><th>狀態</th><th>姓名</th></tr>${rows
      .map((x, i) => `<tr class="${fresh && i === 0 ? "fresh" : ""}"><td>${x.id}</td><td><span class="kind ${x.kind === "教練" ? "coach" : ""}">${x.kind}</span>${x.what}</td><td>${x.when}</td><td>${ST_ZH[x.st] || x.st}</td><td>${x.who}</td></tr>`)
      .join("")}</table>`;
  } catch (e) { $("bookings").textContent = "無法讀取預約資料"; }
}

$("call-btn").onclick = () => (ws ? endCall() : startCall());
$("refresh-btn").onclick = () => loadBookings();
// Send a typed or clicked question into the call (the agent answers by voice as usual)
function sendText(text, label) {
  stopPlayback();  // asking something new cuts off the current answer, like speaking would
  ws.send(JSON.stringify({ type: "text", text }));
  const el = bubble("user", label); addText(el, text); lastSpeaker = null;
}
$("type-form").onsubmit = (ev) => {
  ev.preventDefault();
  const text = $("type-input").value.trim();
  if (!text) return;
  $("type-input").value = "";
  if (ws && ws.readyState === 1) sendText(text, "您（打字）");
  else { pendingQuestion = text; pendingLabel = "您（打字）"; if (!ws) startCall(); }  // connect first, then send
};
// Suggestion buttons: ask at once during a call, or start the call and ask when connected
document.querySelectorAll(".chip").forEach((chip) => {
  chip.onclick = () => {
    const text = chip.textContent.trim();
    chip.classList.add("sent");
    setTimeout(() => chip.classList.remove("sent"), 600);
    if (ws && ws.readyState === 1) sendText(text, "您（點選問題）");
    else { pendingQuestion = text; pendingLabel = "您（點選問題）"; if (!ws) startCall(); }
  };
});
fetch("/api/status").then((r) => r.json()).then((s) => {
  const pill = $("model-pill");
  pill.textContent = s.live_ready ? `Gemini Live · ${s.tools} 個工具已連接` : "尚未設定 GEMINI_API_KEY";
  if (!s.live_ready) pill.classList.add("off");
}).catch(() => {});
loadBookings();
