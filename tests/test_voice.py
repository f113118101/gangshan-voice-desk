"""Tests for the voice layer text clean-up (no network)."""
import voice


def test_simplified_to_traditional_and_domain_words():
    assert voice.clean_transcript("请问崗山运动中心与球场多少钱") == "請問岡山運動中心羽球場多少錢"


def test_spoken_phone_digits_become_numbers():
    assert "0912345678" in voice.clean_transcript("我的电话是零九一二三四五六七八")
    assert "0912345678" in voice.clean_transcript("电话 0912 345 678")


def test_speakable_reads_prices_dates_and_hides_source():
    text = "**空中瑜珈** 2026-12-26 19:00 費用 NT$1,250 🧘\n- 電話 0912xxx678\n（出處：class_rules.md／報名）"
    spoken = voice.speakable(text)
    assert "1250 元" in spoken and "12月26日" in spoken and "19點" in spoken
    assert "出處" not in spoken and "**" not in spoken and "🧘" not in spoken
    assert "叉叉叉" in spoken
