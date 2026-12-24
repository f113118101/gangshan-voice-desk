"""RAG：規章文件切塊 → embedding → cosine 檢索。

- 切塊：依 `##` 標題切段；過長段落再依 CHUNK_CHARS 切開，前後重疊 CHUNK_OVERLAP 字
- 索引快取：文件內容、模型名稱、切塊參數的 hash 相同就讀 rag_index.json，不同才重建
- 檢索：cosine similarity 取 top_k；最高分低於 SCORE_THRESHOLD 視為找不到
embed_texts() 是唯一會打 API 的函式，測試時用假函式取代。
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "rag_docs"
INDEX_PATH = BASE_DIR / "rag_index.json"

CHUNK_CHARS = 400
CHUNK_OVERLAP = 50
TOP_K = 3
# 0.45 太鬆（規章沒有的「無人機」題仍有 0.59）；tests/run_rag_eval.py 掃描後 0.60 可保留 10/10 題並擋掉 3/3 題（餘裕小，見 docs/rag_eval_results.md）
SCORE_THRESHOLD = 0.60
BATCH_SIZE = 16
RETRY_WAITS = (2, 4, 8)


def _env(name, default=""):
    return (os.getenv(name) or default).split("#")[0].strip()


EMBEDDING_API_URL = _env("EMBEDDING_API_URL", "https://www.iai.nkust.edu.tw/aihub/v1/")
EMBEDDING_MODEL_NAME = _env("EMBEDDING_MODEL_NAME", "Embedding")
EMBEDDING_API_KEY = _env("EMBEDDING_API_KEY")

_client = None
_index = None  # {"hash", "chunks": [{doc, title, section, text, vector}]}


class RagError(Exception):
    pass


# ---------- 切塊 ----------

def split_long(text, size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    """超過 size 的文字切成多塊，相鄰兩塊重疊 overlap 字。"""
    if len(text) <= size:
        return [text]
    parts, start = [], 0
    while start < len(text):
        parts.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return parts


def chunk_document(doc_name, markdown):
    """一份 Markdown → chunk 列表。`# ` 是文件標題，`## ` 是章節；`>` 開頭的聲明行不進索引。"""
    title, section, buf, chunks = doc_name, "", [], []

    def flush():
        body = "\n".join(buf).strip()
        if body and section:
            for part in split_long(body):
                chunks.append({"doc": doc_name, "title": title, "section": section, "text": part})
        buf.clear()

    for line in markdown.splitlines():
        if line.startswith("## "):
            flush()
            section = line[3:].strip()
        elif line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith(">"):
            continue
        else:
            buf.append(line)
    flush()
    return chunks


def load_chunks(docs_dir=None):
    docs_dir = Path(docs_dir or DOCS_DIR)
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks += chunk_document(path.name, path.read_text(encoding="utf-8"))
    return chunks


def embed_input(chunk):
    """送去 embedding 的文字：標題 + 章節 + 內文，讓「游泳池」「退費」這類詞也能對上。"""
    return f"{chunk['title']} {chunk['section']}\n{chunk['text']}"


def docs_hash(chunks):
    h = hashlib.sha256()
    h.update(f"{EMBEDDING_MODEL_NAME}|{CHUNK_CHARS}|{CHUNK_OVERLAP}".encode("utf-8"))
    for c in chunks:
        h.update(embed_input(c).encode("utf-8"))
    return h.hexdigest()


# ---------- embedding ----------

def get_client():
    global _client
    if _client is None:
        if not EMBEDDING_API_KEY:
            raise RagError("EMBEDDING_API_KEY is not set")
        _client = OpenAI(base_url=EMBEDDING_API_URL, api_key=EMBEDDING_API_KEY, timeout=30, max_retries=0)
    return _client


def embed_texts(texts):
    """分批送 /embeddings；429 依 2s、4s、8s 退避重試。回傳與 texts 同順序的向量列表。"""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                resp = get_client().embeddings.create(model=EMBEDDING_MODEL_NAME, input=batch)
                vectors += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
                break
            except RateLimitError as e:
                if attempt == len(RETRY_WAITS):
                    raise RagError("embedding rate limited (429)") from e
                time.sleep(RETRY_WAITS[attempt])
            except Exception as e:
                raise RagError(f"{type(e).__name__}: {e}") from e
    return vectors


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---------- 索引 ----------

def build_index(chunks=None, index_path=None):
    """讀快取；hash 不同就重建並寫檔。回傳 index dict。"""
    chunks = load_chunks() if chunks is None else chunks
    path = Path(index_path or INDEX_PATH)
    h = docs_hash(chunks)
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("hash") == h and len(cached.get("chunks", [])) == len(chunks):
                return cached
        except (json.JSONDecodeError, OSError):
            pass
    vectors = embed_texts([embed_input(c) for c in chunks])
    index = {"hash": h, "model": EMBEDDING_MODEL_NAME,
             "chunks": [{**c, "vector": v} for c, v in zip(chunks, vectors)]}
    path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return index


def get_index():
    global _index
    if _index is None:
        _index = build_index()
    return _index


def reset():
    """測試用：清掉記憶體中的索引。"""
    global _index
    _index = None


# ---------- 檢索 ----------

def search(query, top_k=TOP_K, threshold=None, index=None):
    """回傳 [{doc, title, section, text, score}]，最高分低於門檻時回空 list。"""
    threshold = SCORE_THRESHOLD if threshold is None else threshold
    index = index or get_index()
    qv = embed_texts([query])[0]
    scored = sorted(((cosine(qv, c["vector"]), c) for c in index["chunks"]), key=lambda x: -x[0])[:top_k]
    if not scored or scored[0][0] < threshold:
        return []
    return [{"doc": c["doc"], "title": c["title"], "section": c["section"], "text": c["text"],
             "score": round(s, 3)} for s, c in scored if s >= threshold]
