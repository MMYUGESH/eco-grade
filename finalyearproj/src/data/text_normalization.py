"""Multilingual Unicode-preserving text normalization and lingua language detection."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Iterable

from lingua import IsoCode639_1, Language, LanguageDetectorBuilder

# Documented language list covering Open Food Facts European + major world product texts
LINGUA_LANGUAGES: list[Language] = [
    Language.ENGLISH,
    Language.FRENCH,
    Language.GERMAN,
    Language.SPANISH,
    Language.ITALIAN,
    Language.DUTCH,
    Language.PORTUGUESE,
    Language.POLISH,
    Language.SWEDISH,
    Language.DANISH,
    Language.FINNISH,
    Language.BOKMAL,
    Language.CZECH,
    Language.ROMANIAN,
    Language.HUNGARIAN,
    Language.GREEK,
    Language.TURKISH,
    Language.RUSSIAN,
    Language.CATALAN,
    Language.CROATIAN,
    Language.SLOVAK,
    Language.SLOVENE,
    Language.ARABIC,
    Language.CHINESE,
    Language.JAPANESE,
]

LINGUA_LANGUAGE_NAMES: list[str] = [lang.name for lang in LINGUA_LANGUAGES]

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_WHITESPACE_RE = re.compile(r"\s+")
# Strip Open Food Facts allergen-emphasis underscores around tokens (e.g. _lait_ -> lait, _blé_ -> blé)
_ALLERGEN_UNDERSCORE_RE = re.compile(r"(?<!\S)_+|_+(?!\S)|(?<=[^\W_])_+(?=[^\W_])|_")

SHORT_TEXT_MIN_CHARS = 20
LOW_CONFIDENCE_THRESHOLD = 0.50


def normalize_text(s: Any) -> str:
    """Apply Unicode NFC normalization and whitespace cleanup while preserving all accents and punctuation."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    text = str(s)
    if text.lower() == "nan":
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_CHAR_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def model_text(s: Any) -> str:
    """Model-ready text: NFC-normalized with OFF allergen-emphasis underscores removed."""
    norm = normalize_text(s)
    if not norm:
        return ""
    cleaned = norm.replace("_", "")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def grouping_key(s: Any) -> str:
    """Canonical key for duplicate/unseen checks only: casefolded model_text, collapsed whitespace, trailing '.' stripped."""
    mt = model_text(s)
    if not mt:
        return ""
    key = _WHITESPACE_RE.sub(" ", mt).strip().casefold()
    if key.endswith("."):
        key = key[:-1].rstrip()
    return key


def normalize_brand_tokens(raw_brands: Any) -> str:
    """Normalize comma-separated brand names into sorted unique pipe-joined tokens."""
    norm = normalize_text(raw_brands)
    if not norm:
        return ""
    tokens = set()
    for part in norm.split(","):
        tok = _WHITESPACE_RE.sub(" ", part).strip().casefold()
        if tok:
            tokens.add(tok)
    return "|".join(sorted(tokens))


def build_lingua_detector() -> Any:
    return LanguageDetectorBuilder.from_languages(*LINGUA_LANGUAGES).build()


def _lang_to_iso(lang: Language | None) -> str:
    if lang is None:
        return "und"
    iso: IsoCode639_1 | None = lang.iso_code_639_1
    return iso.name.lower() if iso is not None else lang.name.lower()


def detect_languages(
    texts: Iterable[str],
    *,
    is_product_name: bool = False,
    detector: Any = None,
) -> list[dict[str, Any]]:
    """Detect language code, confidence, and reliability status using lingua (reporting only)."""
    text_list = [normalize_text(t) for t in texts]
    if detector is None:
        detector = build_lingua_detector()

    results: list[dict[str, Any]] = [
        {"lang": "und", "confidence": 0.0, "status": "empty"}
        for _ in text_list
    ]
    non_empty_indices = [i for i, t in enumerate(text_list) if len(t) > 0]
    if not non_empty_indices:
        return results

    non_empty_texts = [text_list[i] for i in non_empty_indices]
    conf_lists = detector.compute_language_confidence_values_in_parallel(non_empty_texts)

    for idx, conf_vals in zip(non_empty_indices, conf_lists):
        txt = text_list[idx]
        if not conf_vals:
            results[idx] = {
                "lang": "und",
                "confidence": 0.0,
                "status": "short_text_unreliable" if len(txt) < SHORT_TEXT_MIN_CHARS else "low_confidence",
            }
            continue
        top = conf_vals[0]
        iso_code = _lang_to_iso(top.language)
        conf = float(top.value)
        if len(txt) < SHORT_TEXT_MIN_CHARS:
            status = "short_text_unreliable"
        elif conf < LOW_CONFIDENCE_THRESHOLD:
            status = "low_confidence"
        else:
            status = "ok"
        results[idx] = {
            "lang": iso_code,
            "confidence": round(conf, 6),
            "status": status,
        }

    return results
