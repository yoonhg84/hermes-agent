#!/usr/bin/env python3
"""Preprocess mixed-language text into a more TTS-friendly Korean form.

This module is intentionally conservative: it strongly normalizes numbers,
units, dates, and times, while using a pronunciation dictionary for common
English terms rather than transliterating every token.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PATH_RE = re.compile(r"(?:~|/)[\w./-]+")
_DATE_RE = re.compile(r"(?<!\d)(20\d{2})[년\-/\.\s]+(\d{1,2})[월\-/\.\s]+(\d{1,2})일?(?!\d)")
_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_PERCENT_RE = re.compile(r"(?<!\d)(\d+)\.(\d+)\s*(?:%|percent)", re.IGNORECASE)
_DECIMAL_GB_RE = re.compile(r"(?<!\d)(\d+)\.(\d+)\s*GB", re.IGNORECASE)
_PR_RE = re.compile(r"(?<!\w)PR\s*#?(\d+)", re.IGNORECASE)
_DECIMAL_RE = re.compile(r"(?<!\d)(\d+)\.(\d+)(?!\d)")
_INT_RE = re.compile(r"(?<![\w.])(\d+)(?![\w.])")
_MULTI_SPACE_RE = re.compile(r"\s+")
_COMMA_SPACING_RE = re.compile(r"\s*,\s*")
_SENTENCE_PUNCT_RE = re.compile(r"\s*([.!?])\s*")

_DIGITS = ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_UNITS = [(10_0000_0000_0000, "경"), (10_0000_0000, "억"), (10_0000, "만"), (1000, "천"), (100, "백"), (10, "십")]


def _load_dictionary(dictionary_path: str | None) -> list[tuple[str, str]]:
    if not dictionary_path:
        return []
    try:
        data = yaml.safe_load(Path(dictionary_path).read_text(encoding="utf-8")) or {}
    except Exception:
        return []

    replacements = data.get("replacements") or {}
    ordered: list[tuple[str, str]] = []
    for group in replacements.values():
        if isinstance(group, dict):
            for src, dst in group.items():
                if isinstance(src, str) and isinstance(dst, str):
                    ordered.append((src, dst))
    for item in data.get("special_cases") or []:
        if isinstance(item, dict) and isinstance(item.get("pattern"), str) and isinstance(item.get("spoken"), str):
            ordered.append((item["pattern"], item["spoken"]))
    ordered.sort(key=lambda x: len(x[0]), reverse=True)
    return ordered


def _int_to_korean(num: int) -> str:
    if num == 0:
        return _DIGITS[0]
    if num < 0:
        return "마이너스 " + _int_to_korean(abs(num))

    def under_10000(n: int) -> str:
        parts = []
        for value, name in [(1000, "천"), (100, "백"), (10, "십")]:
            digit = n // value
            if digit:
                parts.append(("" if digit == 1 else _DIGITS[digit]) + name)
                n %= value
        if n:
            parts.append(_DIGITS[n])
        return "".join(parts)

    parts = []
    remaining = num
    for value, name in [(100000000, "억"), (10000, "만")]:
        chunk = remaining // value
        if chunk:
            parts.append(under_10000(chunk) + name)
            remaining %= value
    if remaining:
        parts.append(under_10000(remaining))
    return "".join(parts)


def _month_to_korean(month: int) -> str:
    months = {
        1: "일월", 2: "이월", 3: "삼월", 4: "사월", 5: "오월", 6: "유월",
        7: "칠월", 8: "팔월", 9: "구월", 10: "시월", 11: "십일월", 12: "십이월",
    }
    return months.get(month, _int_to_korean(month) + "월")


def _hour_to_korean(hour: int) -> str:
    hours = {
        0: "영", 1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯",
        7: "일곱", 8: "여덟", 9: "아홉", 10: "열", 11: "열한", 12: "열두",
        13: "열세", 14: "열네", 15: "열다섯", 16: "열여섯", 17: "열일곱",
        18: "열여덟", 19: "열아홉", 20: "스무", 21: "스물한", 22: "스물두",
        23: "스물세",
    }
    return hours.get(hour, _int_to_korean(hour))


def _decimal_to_korean(whole: str, frac: str, suffix: str = "") -> str:
    frac_spoken = " ".join(_DIGITS[int(ch)] for ch in frac)
    return f"{_int_to_korean(int(whole))} 점 {frac_spoken}{suffix}".strip()


def _replace_dictionary(text: str, replacements: list[tuple[str, str]]) -> str:
    for src, dst in replacements:
        text = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, text)
    return text


def _shape_prosody(text: str, strength: str = "medium") -> str:
    out = str(text)
    out = out.replace(";", ",").replace(":", ",")
    out = out.replace("(", ", ").replace(")", ", ")

    opener_patterns = [
        r"\b(안녕하세요|참고로|다만|먼저|그리고|또한|예를 들어|예를 들면|마지막으로|결론적으로|정리하면)\b",
        r"\b(한편|반면에|특히|즉|다시 말해)\b",
    ]
    for pattern in opener_patterns:
        out = re.sub(pattern + r"\s+", lambda m: f"{m.group(1)}, ", out)

    if strength in {"medium", "strong"}:
        out = re.sub(r"\b(하지만|그런데|다만|반면에)\b", r", \1,", out)
        out = re.sub(r"\b(그리고|또|또한)\b", r", \1 ", out)

    if strength == "strong":
        out = re.sub(r"\b(현재|지금|오늘은|이번에는|참고로)\b", r"\1,", out)
        out = re.sub(r"\b(입니다|입니다만|있습니다|없습니다|됩니다|보입니다)\b", r"\1.", out)

    out = _COMMA_SPACING_RE.sub(", ", out)
    out = re.sub(r",\s*,+", ", ", out)
    out = _SENTENCE_PUNCT_RE.sub(r"\1 ", out)
    out = re.sub(r"([가-힣])\s+(그리고|하지만|그런데|또한)\b", r"\1, \2", out)
    out = re.sub(r"\s+", " ", out).strip()

    if out and out[-1] not in ".!?":
        out += "."
    return out


def normalize_tts_text(
    text: str,
    dictionary_path: str | None = None,
    expressive_punctuation: bool = False,
    pause_strength: str = "medium",
) -> str:
    if not text:
        return ""

    out = str(text)
    out = _URL_RE.sub("링크", out)
    out = _PATH_RE.sub("경로", out)

    out = _DATE_RE.sub(lambda m: f"{_int_to_korean(int(m.group(1)))}년 {_month_to_korean(int(m.group(2)))} {_int_to_korean(int(m.group(3)))}일", out)
    out = _TIME_RE.sub(lambda m: f"{_hour_to_korean(int(m.group(1)))} 시" + (f" {_int_to_korean(int(m.group(2)))} 분" if int(m.group(2)) else ""), out)
    out = _PR_RE.sub(lambda m: f"피알 {_int_to_korean(int(m.group(1)))}", out)
    out = _PERCENT_RE.sub(lambda m: _decimal_to_korean(m.group(1), m.group(2), " 퍼센트"), out)
    out = _DECIMAL_GB_RE.sub(lambda m: _decimal_to_korean(m.group(1), m.group(2), " 기가바이트"), out)

    replacements = _load_dictionary(dictionary_path)
    out = _replace_dictionary(out, replacements)

    out = re.sub(r"\bmemory usage\b", "메모리 사용량", out, flags=re.IGNORECASE)
    out = re.sub(r"\bcpu usage\b", "씨피유 사용률", out, flags=re.IGNORECASE)
    out = re.sub(r"\berror rate\b", "에러 레이트", out, flags=re.IGNORECASE)
    out = re.sub(r"\bresponse time\b", "응답 시간", out, flags=re.IGNORECASE)
    out = re.sub(r"\bpercent\b", "퍼센트", out, flags=re.IGNORECASE)

    out = _DECIMAL_RE.sub(lambda m: _decimal_to_korean(m.group(1), m.group(2)), out)
    out = _INT_RE.sub(lambda m: _int_to_korean(int(m.group(0))), out)
    out = out.replace(" #", " ")
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    if expressive_punctuation:
        out = _shape_prosody(out, strength=pause_strength)
    return out


def preprocess_tts_text(text: str, config: dict[str, Any] | None) -> str:
    cfg = config or {}
    preprocessing = cfg.get("preprocessing") if isinstance(cfg, dict) else None
    if not isinstance(preprocessing, dict) or not preprocessing.get("enabled"):
        return text
    dictionary_path = preprocessing.get("dictionary_path") or None
    expressive_punctuation = bool(preprocessing.get("expressive_punctuation"))
    pause_strength = str(preprocessing.get("pause_strength") or "medium").lower().strip()
    if pause_strength not in {"light", "medium", "strong"}:
        pause_strength = "medium"
    return normalize_tts_text(
        text,
        dictionary_path=dictionary_path,
        expressive_punctuation=expressive_punctuation,
        pause_strength=pause_strength,
    )
