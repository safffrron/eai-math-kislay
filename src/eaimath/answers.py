"""Extraction and equivalence checking for free-form math answers.

The hidden leaderboard eval is math, so answers are LaTeX expressions inside
``\\boxed{...}`` rather than multiple-choice letters. Extraction therefore needs
real brace matching (``\\boxed{\\frac{1}{2}}`` breaks any naive regex), and
comparison needs symbolic equivalence (``0.5`` == ``\\frac{1}{2}`` == ``1/2``).
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

BOXED_TOKENS = ("\\boxed", "\\fbox")

# Applied in order when falling back to string comparison.
_STRIP_WRAPPERS = (
    (r"\\left", ""),
    (r"\\right", ""),
    (r"\\!", ""),
    (r"\\,", ""),
    (r"\\;", ""),
    (r"\\ ", " "),
    (r"\\dfrac", r"\\frac"),
    (r"\\tfrac", r"\\frac"),
    (r"\\cdot", "*"),
    (r"\\times", "*"),
    (r"\^\{\\circ\}", ""),
    (r"\^\\circ", ""),
    (r"\\%", ""),
    (r"\\\$", ""),
)


def extract_boxed(text: str) -> str | None:
    """Return the contents of the LAST ``\\boxed{...}`` in ``text``.

    Uses brace-depth matching so nested LaTeX survives. Returns ``None`` when no
    boxed expression is present or the braces never close (a truncated
    generation), which the caller should treat as an unparsed answer.
    """
    if not text:
        return None

    start_idx = -1
    token_len = 0
    for token in BOXED_TOKENS:
        idx = text.rfind(token)
        if idx > start_idx:
            start_idx, token_len = idx, len(token)
    if start_idx == -1:
        return None

    i = start_idx + token_len
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text):
        return None

    # `\boxed 42` (no braces) — take the next non-space run.
    if text[i] != "{":
        match = re.match(r"[^\s$\\]+", text[i:])
        return match.group(0) if match else None

    depth = 0
    content_start = i + 1
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[content_start:i]
        i += 1
    return None  # unclosed brace -> truncated mid-answer


def extract_answer(text: str) -> str | None:
    """Extract a final answer, preferring ``\\boxed{}`` with light fallbacks."""
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed.strip()

    # Fallback: an explicit "answer is X" on one of the last few lines.
    tail = [ln.strip() for ln in text.strip().splitlines() if ln.strip()][-5:]
    pattern = re.compile(
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?([^\s$.,]+)", re.IGNORECASE
    )
    for line in reversed(tail):
        match = pattern.search(line)
        if match:
            return match.group(1).strip()
    return None


def normalize(expr: str) -> str:
    """Aggressively normalize a LaTeX answer for string comparison."""
    if expr is None:
        return ""
    out = expr.strip()
    out = re.sub(r"^\$+|\$+$", "", out).strip()
    out = re.sub(r"^\\\[|\\\]$", "", out).strip()
    for pattern, repl in _STRIP_WRAPPERS:
        out = re.sub(pattern, repl, out)
    out = re.sub(r"\\text\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", out)
    # 1,234,567 -> 1234567 (thousands separators only, not tuples)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", out):
        out = out.replace(",", "")
    out = out.replace(" ", "").rstrip(".")
    # Trailing ".0" and redundant leading "+"
    out = re.sub(r"^\+", "", out)
    if re.fullmatch(r"-?\d+\.0+", out):
        out = out.split(".")[0]
    return out


def _as_number(expr: str) -> float | None:
    """Finite numeric fallback; unrepresentable values use string comparison."""
    text = normalize(expr)
    try:
        value = float(Fraction(text))
        return value if math.isfinite(value) else None
    except (ValueError, ZeroDivisionError, OverflowError):
        pass
    frac = re.fullmatch(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", text)
    if frac:
        try:
            # Divide before converting: huge numerator/denominator can still
            # have a small, representable ratio (unlike inf / inf).
            value = float(Fraction(frac.group(1)) / Fraction(frac.group(2)))
            return value if math.isfinite(value) else None
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
    return None


_MATH_VERIFY_STATE: dict[str, object] = {}


def _math_verify():
    """Lazily import math_verify; cache the failure so we only warn once."""
    if "fn" not in _MATH_VERIFY_STATE:
        try:
            from math_verify import parse, verify

            _MATH_VERIFY_STATE["fn"] = (parse, verify)
        except Exception:  # pragma: no cover - depends on optional install
            _MATH_VERIFY_STATE["fn"] = None
    return _MATH_VERIFY_STATE["fn"]


def answers_match(predicted: str | None, gold: str) -> bool:
    """True when ``predicted`` is mathematically equivalent to ``gold``.

    Tries symbolic equivalence via ``math_verify`` first, then numeric
    comparison, then normalized string equality. Each stage is a superset of
    what the next can catch, so a False here means all three disagreed.
    """
    if predicted is None:
        return False

    checker = _math_verify()
    if checker is not None:
        parse, verify = checker
        try:
            if verify(parse(f"${gold}$"), parse(f"${predicted}$")):
                return True
        except Exception:
            pass  # malformed LaTeX -> fall through to the cheaper checks

    pred_num, gold_num = _as_number(predicted), _as_number(gold)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) < 1e-6

    return normalize(predicted) == normalize(gold)
