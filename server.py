"""Web server: the real-time voice page (Gemini Live) and the push-to-talk page (NKUST iAI).

Run: python server.py   then open http://127.0.0.1:8000
  /          real-time call page (static/index.html), WebSocket /ws/live
  /classic   push-to-talk Gradio app (app.py): ASR -> Furen-large agent -> TTS
"""
import os
import threading
from pathlib import Path

import gradio as gr
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import app as classic
import db
import live
import tools

BASE_DIR = Path(__file__).resolve().parent
STATIC = BASE_DIR / "static"

server = FastAPI(title="Gangshan Voice Desk")
server.mount("/static", StaticFiles(directory=STATIC), name="static")


@server.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@server.get("/api/status")
def status():
    return {"live_model": live.LIVE_MODEL, "live_ready": bool(live.GEMINI_API_KEY),
            "llm_model": classic.agent.MODEL_NAME, "tools": len(tools.TOOL_SCHEMAS)}


@server.get("/api/bookings")
def bookings():
    g_rows, p_rows = classic.booking_tables()
    return JSONResponse({"group": g_rows[:10], "private": p_rows[:10]})  # the page merges them, newest first


@server.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    try:
        await live.bridge(ws)
    except WebSocketDisconnect:
        pass
    except Exception as e:  # keep the server alive; tell the page what happened
        try:
            await ws.send_json({"type": "error", "text": f"{type(e).__name__}: {e}"[:300]})
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


db.init_db()
threading.Thread(target=classic.detect_mode_at_startup, daemon=True).start()  # first question does not wait for it
server = gr.mount_gradio_app(server, classic.build_ui(), path="/classic", theme=classic.THEME, css=classic.CSS,
                             allowed_paths=[str(classic.AUDIO_DIR)])

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"Open http://127.0.0.1:{port}  (real-time)   and  http://127.0.0.1:{port}/classic  (push-to-talk)")
    uvicorn.run(server, host="127.0.0.1", port=port)
