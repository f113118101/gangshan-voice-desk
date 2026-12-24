"""日期換算測試：固定「今天」為週一 2026-10-26 與週日 2026-11-01。"""
import sys
from datetime import date
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dates

MON = date(2026, 10, 26)
SUN = date(2026, 11, 1)


def get(text, today):
    return {p: d.isoformat() for p, d in dates.resolve(text, today)}


def test_monday_this_and_next_week():
    r = get("這週六的空中瑜珈，下週二也可以，本週五呢？", MON)
    assert r == {"這週六": "2026-10-31", "下週二": "2026-11-03", "本週五": "2026-10-30"}


def test_sunday_this_week_is_the_week_that_ends_today():
    # 週日當天：這週 = 10-26 到 11-01；下週 = 11-02 到 11-08（與 prompt 的規則一致）
    r = get("這週日、這週六、下週一、下週日", SUN)
    assert r == {"這週日": "2026-11-01", "這週六": "2026-10-31", "下週一": "2026-11-02", "下週日": "2026-11-08"}


def test_relative_days():
    assert get("今天明天後天", MON) == {"今天": "2026-10-26", "明天": "2026-10-27", "後天": "2026-10-28"}
    assert get("明天", SUN) == {"明天": "2026-11-02"}


def test_bare_weekday_is_next_occurrence_from_today():
    assert get("週六", MON) == {"週六": "2026-10-31"}
    assert get("週一", MON) == {"週一": "2026-10-26"}  # 今天就是週一
    assert get("週六", SUN) == {"週六": "2026-11-07"}
    assert get("星期天", MON) == {"星期天": "2026-11-01"}


def test_variants_and_no_double_match():
    r = get("下禮拜三 這個星期四 本周五", MON)
    assert r == {"下禮拜三": "2026-11-04", "這個星期四": "2026-10-29", "本周五": "2026-10-30"}
    assert len(dates.resolve("這週六", MON)) == 1  # 「這週六」不會再被當成裸的「週六」


def test_past_and_recurring_phrases_are_not_converted():
    assert dates.resolve("上週六我有來，每週六都去", MON) == []


def test_annotate_appends_line_and_keeps_plain_text():
    assert dates.annotate("營業到幾點？", MON) == "營業到幾點？"
    out = dates.annotate("這週六的空中瑜珈還有名額嗎？", SUN)
    assert out.startswith("這週六的空中瑜珈還有名額嗎？\n")
    assert "這週六＝2026-10-31 週六" in out
