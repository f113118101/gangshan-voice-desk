"""RAG、規章檢索工具、查詢預約的單元測試（不打 API：embedding 用字元雜湊的假函式）。

執行：python -m pytest tests -v
"""
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import db
import prompts
import rag
from tools import execute_tool

REAL_EMBED = rag.embed_texts  # fixture 會換成假函式，429 測試要用真的
NOW = datetime(2026, 10, 26, 10, 0)  # 週一
PHONE = "0912345678"


def fake_embed(texts):
    """每個字元雜湊到 64 維的計數向量；共用字元越多，cosine 越高。"""
    vecs = []
    for t in texts:
        v = [0.0] * 64
        for ch in t:
            v[ord(ch) % 64] += 1.0
        vecs.append(v)
    return vecs


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(db, "now", lambda: NOW)
    db.init_db()
    monkeypatch.setattr(rag, "INDEX_PATH", tmp_path / "rag_index.json")
    monkeypatch.setattr(rag, "embed_texts", fake_embed)
    rag.reset()
    yield
    rag.reset()


def call(name, **args):
    return execute_tool(name, args)


# ---------- 切塊 ----------

def test_chunk_by_h2_and_skip_disclaimer():
    md = "# 標題\n\n> 示範資料聲明\n\n## 甲\n內容甲\n\n## 乙\n內容乙\n"
    chunks = rag.chunk_document("x.md", md)
    assert [(c["section"], c["text"]) for c in chunks] == [("甲", "內容甲"), ("乙", "內容乙")]
    assert all(c["doc"] == "x.md" and c["title"] == "標題" for c in chunks)


def test_split_long_overlap():
    text = "".join(chr(0x4e00 + i) for i in range(1000))
    parts = rag.split_long(text, size=400, overlap=50)
    assert all(len(p) <= 400 for p in parts)
    assert parts[0][-50:] == parts[1][:50]
    assert parts[-1].endswith(text[-10:])
    assert rag.split_long("短", 400, 50) == ["短"]


def test_real_documents_chunk_cleanly():
    chunks = rag.load_chunks()
    assert len(chunks) >= 40
    assert {c["doc"] for c in chunks} >= {"pool_rules.md", "gym_rules.md", "refund_and_tickets.md"}
    assert all(c["section"] and c["text"] for c in chunks)
    assert all(len(c["text"]) <= rag.CHUNK_CHARS for c in chunks)


# ---------- cosine / 檢索 / 門檻 ----------

def test_cosine():
    assert rag.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert rag.cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert rag.cosine([0, 0], [1, 1]) == 0.0


def small_index():
    chunks = [{"doc": "a.md", "title": "A", "section": "游泳池", "text": "游泳池 泳帽 泳衣 兒童 陪同"},
              {"doc": "b.md", "title": "B", "section": "羽球", "text": "羽球 場地 租借 取消 退費"}]
    return rag.build_index(chunks)


def test_search_ranks_and_threshold():
    idx = small_index()
    hits = rag.search("游泳池 泳帽", index=idx, threshold=0.1)
    assert hits[0]["doc"] == "a.md" and hits[0]["score"] >= hits[-1]["score"]
    assert rag.search("游泳池 泳帽", index=idx, threshold=0.99) == []
    assert len(rag.search("羽球", top_k=1, index=idx, threshold=0.0)) == 1


# ---------- 索引快取 ----------

def test_cache_reused_when_hash_same(monkeypatch):
    calls = []
    monkeypatch.setattr(rag, "embed_texts", lambda texts: (calls.append(len(texts)), fake_embed(texts))[1])
    chunks = [{"doc": "a.md", "title": "A", "section": "S", "text": "內容"}]
    rag.build_index(chunks)
    rag.build_index(chunks)
    assert calls == [1]  # 第二次讀 rag_index.json，沒再呼叫 embedding
    rag.build_index([{**chunks[0], "text": "內容改了"}])
    assert calls == [1, 1]  # 文件內容變了 → 重建


def test_hash_changes_with_model(monkeypatch):
    chunks = [{"doc": "a.md", "title": "A", "section": "S", "text": "內容"}]
    h1 = rag.docs_hash(chunks)
    monkeypatch.setattr(rag, "EMBEDDING_MODEL_NAME", "other")
    assert rag.docs_hash(chunks) != h1


def test_embed_texts_batches_and_retries_429(monkeypatch):
    from openai import RateLimitError

    sizes, state = [], {"fail": 1}

    class Item:
        def __init__(self, i):
            self.index, self.embedding = i, [float(i)]

    class Emb:
        def create(self, model, input):
            if state["fail"]:
                state["fail"] -= 1
                raise RateLimitError("429", response=type("R", (), {"status_code": 429, "headers": {},
                                                                    "request": None})(), body=None)
            sizes.append(len(input))
            return type("Resp", (), {"data": [Item(i) for i in range(len(input))]})()

    client = type("C", (), {"embeddings": Emb()})()
    monkeypatch.setattr(rag, "embed_texts", REAL_EMBED)
    monkeypatch.setattr(rag, "get_client", lambda: client)
    monkeypatch.setattr(rag, "RETRY_WAITS", (0, 0, 0))
    vecs = REAL_EMBED([str(i) for i in range(20)])
    assert len(vecs) == 20 and sizes == [16, 4]


# ---------- search_rules 工具 ----------

def test_search_rules_found_and_not_found(monkeypatch):
    monkeypatch.setattr(rag, "_index", small_index())
    r = call("search_rules", query="游泳池 泳帽 兒童")
    assert r["found"] is True
    assert set(r["results"][0]) == {"doc", "section", "text", "score"}
    monkeypatch.setattr(rag, "SCORE_THRESHOLD", 0.999)
    r = call("search_rules", query="無人機")
    assert r["found"] is False and r["reason"] == "no rule matched" and "transfer_to_human" in r["next_step"]


def test_search_rules_api_error_is_returned_not_raised(monkeypatch):
    def boom(texts):
        raise rag.RagError("down")

    monkeypatch.setattr(rag, "embed_texts", boom)
    monkeypatch.setattr(rag, "_index", {"chunks": []})
    r = call("search_rules", query="x")
    assert "error" in r


# ---------- find_my_bookings / get_booking ----------

def make_group_booking():
    p = call("book_group_class", class_id="G01", session_date="2026-10-31", member_name="王小明", phone=PHONE)
    return call("book_group_class", class_id="G01", session_date="2026-10-31", member_name="王小明", phone=PHONE,
                confirm_token=p["confirm_token"])


def make_private_booking():
    p = call("book_private_session", coach_id="C01", date="2026-10-27", start_time="14:00",
             member_name="王小明", phone=PHONE)
    return call("book_private_session", coach_id="C01", date="2026-10-27", start_time="14:00",
                member_name="王小明", phone=PHONE, confirm_token=p["confirm_token"])


def test_find_my_bookings_lists_both_types_masked():
    g, p = make_group_booking(), make_private_booking()
    assert g["status"] == "booked" and p["status"] == "booked"
    r = call("find_my_bookings", phone=PHONE)
    assert r["found"] and r["count"] == 2
    assert {b["booking_type"] for b in r["bookings"]} == {"group", "private"}
    assert all(b["phone"] == "0912xxx678" and b["member_name"] == "王○明" for b in r["bookings"])


def test_find_my_bookings_none_and_cancelled():
    assert call("find_my_bookings", phone=PHONE)["found"] is False
    g = make_group_booking()
    p = call("cancel_booking", booking_type="group", booking_id=g["booking_id"], phone=PHONE)
    call("cancel_booking", booking_type="group", booking_id=g["booking_id"], phone=PHONE,
         confirm_token=p["confirm_token"])
    r = call("find_my_bookings", phone=PHONE)
    assert r["found"] is False and prompts.BOOKING_NOT_FOUND in r["next_step"]


def test_find_my_bookings_rejects_bad_phone():
    assert "error" in call("find_my_bookings", phone="123")


def test_get_booking_found_accepts_b_prefix():
    g = make_group_booking()
    r = call("get_booking", booking_id=f"B{g['booking_id']}", phone=PHONE)
    assert r["found"] and r["bookings"][0]["booking_id"] == g["booking_id"]
    assert r["bookings"][0]["class"] == "空中瑜珈"


def test_get_booking_b9999_not_found():
    r = call("get_booking", booking_id="B9999", phone=PHONE)
    assert r["found"] is False and prompts.BOOKING_NOT_FOUND in r["next_step"]


def test_get_booking_wrong_phone_looks_like_not_found():
    g = make_group_booking()
    r = call("get_booking", booking_id=g["booking_id"], phone="0999999999")
    assert r["found"] is False
    assert call("get_booking", booking_id="abc", phone=PHONE).get("error")


# ---------- prompt 固定句子 ----------

def test_prompt_contains_fixed_sentences_and_five_parts():
    text = prompts.build_system_prompt(NOW)
    for s in (prompts.REFUSE_OUT_OF_SCOPE, prompts.REFUSE_NO_DATA, prompts.BOOKING_NOT_FOUND,
              prompts.REFUSE_JAILBREAK, prompts.OPENING_LINE):
        assert s in text
    for head in ("## 1. Role and goal", "## 2. Scope", "## 3. Interaction rules",
                 "## 4. Refusals and special cases", "## 5. Opening line"):
        assert head in text


def test_app_greeting_is_prompt_opening_line():
    import app
    assert app.GREETING is prompts.OPENING_LINE
