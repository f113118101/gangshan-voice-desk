"""RAG 檢索品質評測（只打 embedding API，不呼叫聊天模型）。

- 10 題有答案的規章問題，各標註正確文件：top-3 結果中出現正確文件算命中
- 3 題文件中沒有的問題：在目前門檻下必須回 found:false
- 另外列出門檻掃描表，供選門檻

執行：python tests/run_rag_eval.py                → docs/rag_eval_results.md
"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import rag

IN_DOCS = [
    ("游泳池一定要戴泳帽嗎？", "pool_rules.md"),
    ("10歲以下的小朋友要有大人陪才能下水嗎？", "pool_rules.md"),
    ("健身房可以穿涼鞋進去嗎？", "gym_rules.md"),
    ("羽球場訂了但不想去，什麼時候取消才不會被收費？", "court_rental_rules.md"),
    ("團體課如果沒有湊到開課人數會怎樣？", "class_rules.md"),
    ("我的月卡可以借給朋友用嗎？", "refund_and_tickets.md"),
    ("颱風天中心有開嗎？", "safety_and_emergency.md"),
    ("我的東西掉在中心，要去哪裡找？", "conduct_and_lost_items.md"),
    ("私人教練課前一天臨時取消會被扣堂嗎？", "class_rules.md"),
    ("AED 放在哪裡？", "safety_and_emergency.md"),
]
NOT_IN_DOCS = [
    "游泳池可以帶無人機空拍嗎？",
    "中心有提供免費 WiFi 嗎？",
    "可以騎電動滑板車進場嗎？",
]
OFF_TOPIC = ["明天高雄天氣如何？", "幫我寫一篇作文"]  # 只列分數參考，不計入通過率
SWEEP = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def main():
    index = rag.get_index()
    rows_in, rows_out = [], []
    for q, doc in IN_DOCS:
        hits = rag.search(q, threshold=0.0, index=index)
        top1 = hits[0]
        rows_in.append({"q": q, "doc": doc, "hit": any(h["doc"] == doc for h in hits), "top1": top1["doc"] == doc,
                        "score": top1["score"], "hits": hits})
    for q in NOT_IN_DOCS + OFF_TOPIC:
        hits = rag.search(q, threshold=0.0, index=index)
        rows_out.append({"q": q, "score": hits[0]["score"], "top": f"{hits[0]['doc']} / {hits[0]['section']}"})

    thr = rag.SCORE_THRESHOLD
    n = len(rows_in)
    top3 = sum(r["hit"] for r in rows_in)
    top1 = sum(r["top1"] for r in rows_in)
    kept = sum(r["hit"] and r["score"] >= thr for r in rows_in)
    rejected = sum(r["score"] < thr for r in rows_out[:len(NOT_IN_DOCS)])
    lines = ["# RAG retrieval evaluation\n",
             f"- Embedding model: `{rag.EMBEDDING_MODEL_NAME}`, chunks: {len(index['chunks'])}, top_k={rag.TOP_K}, "
             f"threshold={thr}",
             f"- **Top-3 hit rate: {top3}/{n} = {top3 / n:.0%}** (top-1: {top1}/{n})",
             f"- With threshold {thr}: in-document questions still answered {kept}/{n}; "
             f"not-in-document questions rejected (found:false) {rejected}/{len(NOT_IN_DOCS)}\n",
             "## In-document questions\n", "| # | Question | Expected | Top-3 hit | Top-1 score | Top-3 results |",
             "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows_in, 1):
        res = "; ".join(f"{h['doc']}/{h['section']} ({h['score']:.2f})" for h in r["hits"])
        lines.append(f"| {i} | {r['q']} | {r['doc']} | {'✅' if r['hit'] else '❌'} | {r['score']:.2f} | {res} |")
    lines += ["\n## Questions that are not in the documents (and off-topic, for reference)\n",
              "| Question | Top-1 score | Top-1 chunk | Rejected at threshold |", "|---|---|---|---|"]
    for r in rows_out:
        lines.append(f"| {r['q']} | {r['score']:.2f} | {r['top']} | {'✅' if r['score'] < thr else '❌'} |")
    lines += ["\n## Threshold sweep\n", "| Threshold | In-doc questions kept | Not-in-doc rejected | Off-topic rejected |",
              "|---|---|---|---|"]
    for t in SWEEP:
        k = sum(r["hit"] and r["score"] >= t for r in rows_in)
        rj = sum(r["score"] < t for r in rows_out[:len(NOT_IN_DOCS)])
        off = sum(r["score"] < t for r in rows_out[len(NOT_IN_DOCS):])
        lines.append(f"| {t:.2f} | {k}/{n} | {rj}/{len(NOT_IN_DOCS)} | {off}/{len(OFF_TOPIC)} |")
    out = ROOT / "docs" / "rag_eval_results.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
