"""Transcript normalization for the English G2P dictionary and MFA."""

from __future__ import annotations

import re
import unicodedata

from num2words import num2words
from unidecode import unidecode


def _number_words(value: int, **kwargs) -> str:
    try:
        return num2words(value, **kwargs)
    except Exception:
        return " ".join(num2words(int(digit)) for digit in str(value) if digit.isdigit())


def _time(match: re.Match[str]) -> str:
    hour, minute = int(match.group(1)), int(match.group(2))
    if minute == 0:
        return f" {_number_words(hour)} "
    minute_words = (
        f"oh {_number_words(minute)}" if minute < 10 else _number_words(minute)
    )
    return f" {_number_words(hour)} {minute_words} "


def _number(match: re.Match[str]) -> str:
    value = match.group(0)
    if "." in value:
        whole, fraction = value.split(".", 1)
        return (
            f" {_number_words(int(whole.replace(',', '') or 0))} point "
            f"{' '.join(_number_words(int(digit)) for digit in fraction)} "
        )
    if "," in value:
        return f" {_number_words(int(value.replace(',', '')))} "
    if len(value) == 4 and 1100 <= int(value) <= 2099:
        return f" {_number_words(int(value), to='year')} "
    if len(value) > 6 or (len(value) > 1 and value[0] == "0"):
        return " " + " ".join(_number_words(int(digit)) for digit in value) + " "
    return f" {_number_words(int(value))} "


def normalize_text(text: str) -> str:
    """Convert an English transcript into plain lowercase words for MFA."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    value = unidecode(unicodedata.normalize("NFKC", text))
    value = re.sub(
        r"\b(\d+)(st|nd|rd|th)\b",
        lambda match: f" {_number_words(int(match.group(1)), to='ordinal')} ",
        value,
    )
    value = re.sub(r"\b(\d{1,2}):(\d{2})\b", _time, value)
    value = re.sub(r"(\d)%", r"\1 percent", value)
    value = re.sub(r"\$(\d+(?:,\d{3})*(?:\.\d+)?)", r"\1 dollars", value)
    value = re.sub(r"([A-Za-z])(\d)", r"\1 \2", value)
    value = re.sub(r"(\d)([A-Za-z])", r"\1 \2", value)
    value = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", _number, value)
    value = value.lower().replace("&", " and ").replace("+", " plus ").replace("$", " dollars ")
    value = re.sub(r"[-/_.]", " ", value)
    value = re.sub(r"[^a-z' ]+", " ", value)
    return " ".join(word.strip("'") for word in value.split() if word.strip("'"))


def word_list(text: str) -> list[str]:
    return normalize_text(text).split()
