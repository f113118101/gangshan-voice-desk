"""驗證 embedding 連線：印出向量維度，並確認相近句子的相似度高於不相關句子。"""
import math
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def _env(name, default=""):
    return (os.getenv(name) or default).split("#")[0].strip()


URL = _env("EMBEDDING_API_URL")
MODEL = _env("EMBEDDING_MODEL_NAME", "Embedding")
KEY = _env("EMBEDDING_API_KEY")

TEXTS = [
    "游泳池可以帶小孩嗎？",
    "10歲以下兒童須由成人陪同下水。",
    "羽球場尖峰時段的價格",
]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main():
    if not (URL and KEY):
        sys.exit("請先在 .env 設定 EMBEDDING_API_URL / EMBEDDING_MODEL_NAME / EMBEDDING_API_KEY")
    client = OpenAI(base_url=URL, api_key=KEY, timeout=30)
    resp = client.embeddings.create(model=MODEL, input=TEXTS)
    vecs = [d.embedding for d in resp.data]
    print(f"model={MODEL} 筆數={len(vecs)} 維度={len(vecs[0])}")
    print(f"相關句 cos(0,1) = {cosine(vecs[0], vecs[1]):.3f}")
    print(f"不相關 cos(0,2) = {cosine(vecs[0], vecs[2]):.3f}")


if __name__ == "__main__":
    main()
