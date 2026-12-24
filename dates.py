"""把客人訊息中的相對日期（今天、明天、這週六、下週二、週六…）用程式換算成實際日期。

週的定義與 prompts.py 一致：週一到週日為一週；「下週X」= 下一個週一到週日那一週的 X。
換算結果以一行附在訊息後面，模型直接使用，不自己推算。
"""
import re
from datetime import timedelta

DAY_NUM = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
DAY_ZH = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]
RELATIVE_DAYS = {"今天": 0, "明天": 1, "後天": 2}
WEEK_WORD = "(?:週|周|禮拜|星期)"
DAY_CHAR = "[一二三四五六日天]"
# 「這週六」「下禮拜二」「週六」；裸的「週六」前面不能是 這/本/下/上/每/個（避免重複或誤判「上週六」「每週六」）
PATTERN = re.compile(
    rf"(?P<rel>今天|明天|後天)|(?P<pre>這|本|下)個?{WEEK_WORD}(?P<d1>{DAY_CHAR})|(?<![這本下上每個]){WEEK_WORD}(?P<d2>{DAY_CHAR})")


def resolve(text, today):
    """回傳 [(原文, date)]，同一個說法只列一次。"""
    monday = today - timedelta(days=today.weekday())
    found = {}
    for m in PATTERN.finditer(text):
        phrase = m.group(0)
        if m.group("rel"):
            d = today + timedelta(days=RELATIVE_DAYS[phrase])
        elif m.group("pre"):
            n = DAY_NUM[m.group("d1")]
            d = monday + timedelta(days=n + (7 if m.group("pre") == "下" else 0))
        else:  # 裸的「週X」：從今天起算最近的那一天（今天就是 X 則為今天）
            n = DAY_NUM[m.group("d2")]
            d = today + timedelta(days=(n - today.weekday()) % 7)
        found.setdefault(phrase, d)
    return list(found.items())


def annotate(text, today):
    items = resolve(text, today)
    if not items:
        return text
    parts = [f"{p}＝{d.isoformat()} {DAY_ZH[d.weekday()]}" for p, d in items]
    return f"{text}\n（日期換算，請直接使用：{'；'.join(parts)}）"
