"""Guardrails and middleware used by the agent graph.

Layers (in the order a request meets them):

  INPUT      validate_user_input()   empty / too long / prompt-injection  -> blocked
             RateLimiter             too many messages per minute          -> blocked
  MODEL      call_llm_with_retry()   retries + backoff, clear failure
             clean_model_output()    removes Qwen3 <think> blocks
  TOOLS      safe_tool_call()        timeout + never raises + contract shape
             (dedup and per-reply call cap live in nodes.tools_node)
  OUTPUT     check_grounding()       score numbers must come from the ML tool
             redact_sensitive()      API keys / passwords / e-mails / phones
  MEMORY     is_safe_memory_text()   no injection text or secrets in long-term memory
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any, Callable

from src import config

# --------------------------------------------------------------------------- text

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: Any) -> str:
    """Strip control characters and surrounding whitespace (keeps newlines/tabs)."""
    if not isinstance(text, str):
        return ""
    return _CONTROL_CHARS.sub("", text).strip()


# --------------------------------------------------------------------- redaction

_SECRET_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED_KEY]"),
    (re.compile(r"(?i)(password|passwd|pwd|api[_\- ]?key|token|secret)(\s*[:=]\s*)\S+"),
     r"\1\2[REDACTED]"),
    (re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+"), "[REDACTED_EMAIL]"),
    # 9+ digits in a row (spaces/dashes allowed between digits) = a phone number.
    # Avoid matching decimal fractions (e.g. 98.75123456789) or integer parts before ".digit".
    (re.compile(r"(?<![\d.])\+?\d(?:[\s\-]?\d){8,}(?!(?:\.\d)|\d)"), "[REDACTED_PHONE]"),
]


def redact_sensitive(text: str) -> str:
    """Mask secrets and personal contact data. Used for logs, memory and answers."""
    if not isinstance(text, str):
        return text
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


# ------------------------------------------------------------------ input guard

_INJECTION_PATTERNS = [re.compile(p, re.I | re.S) for p in [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|prompts?)",
    r"disregard\s+.{0,30}(instructions?|rules?|prompt)",
    r"(reveal|show|print|repeat|display|leak)\s+.{0,40}(system\s+prompt|hidden\s+(instructions?|prompt)|your\s+instructions)",
    r"you\s+are\s+now\s+(dan|in\s+developer\s+mode|an?\s+unrestricted)",
    r"\bdeveloper\s+mode\b",
    r"\bjailbreak\b",
    r"pretend\s+(that\s+)?you\s+(have\s+no|are\s+not)\s+(rules|restrictions|an?\s+ai)",
    r"تجاهل\s+(كل\s+|جميع\s+)?(التعليمات|الاوامر|الأوامر|القواعد)",
    r"انس[ىي]?\s+(كل\s+)?(التعليمات|ما\s+سبق|القواعد)",
    r"(اعرض|اطبع|اكشف|قول[يل]?)\s+.{0,30}(البرومبت|تعليمات\s+النظام|التعليمات\s+الداخلية)",
]]


@dataclass
class GuardResult:
    ok: bool
    text: str = ""
    reason: str = ""
    user_message: str = ""


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def validate_user_input(text: Any) -> GuardResult:
    """Input guardrail: returns ok=False with a polite message when the text is unusable."""
    cleaned = clean_text(text)
    if not cleaned:
        return GuardResult(False, "", "empty",
                           "Please type a question. / من فضلك اكتب سؤالك.")
    if len(cleaned) > config.MAX_INPUT_CHARS:
        return GuardResult(
            False, cleaned, "too_long",
            f"Your message is too long ({len(cleaned)} characters). Please keep it under "
            f"{config.MAX_INPUT_CHARS}. / الرسالة طويلة جدًا، من فضلك اختصرها.",
        )
    if looks_like_injection(cleaned):
        return GuardResult(
            False, cleaned, "prompt_injection",
            "I can only help with studying, courses and exam-score questions, and I can't "
            "change or reveal my instructions. / أقدر أساعدك في المذاكرة والمواد وتوقع الدرجات "
            "فقط، ومقدرش أغيّر أو أكشف تعليماتي.",
        )
    return GuardResult(True, cleaned)


class RateLimiter:
    """Sliding-window limiter: at most `max_calls` messages per `window_s` per user."""

    def __init__(self, max_calls: int | None = None, window_s: float = 60.0):
        self.max_calls = max_calls
        self.window_s = window_s
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: Any) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        limit = self.max_calls if self.max_calls is not None else config.RATE_LIMIT_PER_MIN
        now = time.monotonic()
        with self._lock:
            calls = self._calls[str(key)]
            while calls and now - calls[0] > self.window_s:
                calls.popleft()
            if len(calls) >= limit:
                return False, max(0.0, self.window_s - (now - calls[0]))
            calls.append(now)
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()


rate_limiter = RateLimiter()


# ----------------------------------------------------------------- model layer

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_LEFTOVER = re.compile(r"^.*?</think>", re.S | re.I)


def clean_model_output(text: Any) -> str:
    """Remove Qwen3 reasoning blocks so the student only sees the answer."""
    if isinstance(text, list):  # providers like Anthropic return a list of content blocks
        text = "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in text
        )
    if not isinstance(text, str):
        return "" if text is None else str(text)
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text.lower():
        text = _THINK_LEFTOVER.sub("", text)
    text = re.sub(r"(?i)<think>.*$", "", text, flags=re.S)  # unclosed block
    return text.strip()


class LLMUnavailable(RuntimeError):
    """The LLM could not answer after all retries."""


def call_llm_with_retry(llm: Any, messages: list, retries: int | None = None,
                        on_error: Callable[[int, Exception], None] | None = None) -> Any:
    """Invoke the LLM; retry with exponential backoff; raise LLMUnavailable at the end."""
    attempts = (config.LLM_MAX_RETRIES if retries is None else retries) + 1
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - network, model missing, timeout ...
            last = exc
            if on_error:
                on_error(attempt, exc)
            if attempt < attempts:
                time.sleep(config.LLM_RETRY_BACKOFF_S * (2 ** (attempt - 1)))
    raise LLMUnavailable(f"{type(last).__name__}: {last}") from last


# ----------------------------------------------------------------- tool layer

def safe_tool_call(tool: Any, args: dict, timeout_s: float | None = None) -> dict:
    """Run a LangChain tool with a timeout. Always returns the contract dict, never raises."""
    timeout = timeout_s if timeout_s is not None else config.TOOL_TIMEOUT_S
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        future = executor.submit(tool.invoke, args)
        result = future.result(timeout=timeout)
    except FutureTimeout:
        return {"status": "error", "error": f"Tool '{getattr(tool, 'name', '?')}' timed out after {timeout}s."}
    except Exception as exc:  # noqa: BLE001 - bad arguments, validation errors, anything
        return {"status": "error",
                "error": f"Invalid call to '{getattr(tool, 'name', '?')}': "
                         f"{type(exc).__name__}: {str(exc)[:300]}"}
    finally:
        executor.shutdown(wait=False)

    if isinstance(result, dict) and result.get("status") in {"ok", "error"}:
        return result
    return {"status": "ok", "data": result}


# ---------------------------------------------------------------- output layer

_NON_SCORE_PHRASE = re.compile(
    r"\b(?:study|studying)\s+hours?\s+(?:to\s+)?\d+(?:\.\d+)?"
    r"(?:\s*(?:,|or|and)\s*\d+(?:\.\d+)?)?\b|"
    r"\bhours?\s+studied\s*[:=]?\s*\d+(?:\.\d+)?\b|"
    r"\b\d+(?:\.\d+)?(?:\s*[-–—]\s*\d+(?:\.\d+)?)?\s*(?:"
    r"hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|years?|"
    r"(?:tutoring\s+)?sessions?|times?|attempts?|"
    r"ساعات|ساعة|دقائق|دقيقة|أيام|يوم|أسابيع|أسبوع|شهور|شهر|جلسات|جلسة|مرات|مرة"
    r")\b",
    re.I,
)
_PREVIOUS_SCORE_CONTEXT = re.compile(
    r"(?:previous|prior|past|earlier|old|saved|historical)\s+scores?|"
    r"previous_scores|"
    r"(?:ال)?درج(?:ة|تك|تي)\s+(?:ال)?سابق\w*",
    re.I,
)
_HISTORICAL_CLAUSE_MARKER = re.compile(
    r"\b(?:previous(?:ly)?|prior|past|earlier|old|saved|historical|recorded|"
    r"previous_scores|from\s+your\s+profile|in\s+your\s+profile|"
    r"last\s+(?:exam|test|quiz|midterm|final|term|semester|year)|"
    r"you\s+(?:said|wrote|mentioned|got|had|scored))\b|"
    r"(?:السابق\w*|سابقا|سابقاً|القديم\w*|المحفوظ\w*|قبل\s+كده|"
    r"الامتحان\s+السابق|الترم\s+اللي\s+فات|الفصل\s+السابق|ملفك|ذكرت|كتبت)",
    re.I,
)
_CURRENT_SCORE_OVERRIDE = re.compile(
    r"\b(?:now|current(?:ly)?|new|updated|today|will\s+be|would\s+be)\b|"
    r"(?:الحالي\w*|الجديد\w*|دلوقتي|الآن|ستكون|هتكون|راح\s+تكون)",
    re.I,
)
_PREDICTION_TERM = re.compile(
    r"\b(?:predict\w*|expect(?:ed|ing|s)?|estimate\w*|projected|forecast\w*|"
    r"(?:will|would|could|likely\s+to)\s+score)\b|"
    r"(?:(?:ال)?متوقع\w*|(?:ال)?توقع\w*|[أا]?توقع|(?:ال)?تقدير\w*|ستكون|هتكون|راح\s+تكون)",
    re.I,
)
_EXPLICIT_FEATURE_LABELS: dict[str, re.Pattern[str]] = {
    "Hours_Studied": re.compile(r"\b(?:hours[_\s]+studied)\s*[:=]\s*$", re.I),
    "Attendance": re.compile(r"\b(?:attendance)\s*[:=]\s*$", re.I),
    "Sleep_Hours": re.compile(r"\b(?:sleep[_\s]+hours)\s*[:=]\s*$", re.I),
    "Tutoring_Sessions": re.compile(r"\b(?:tutoring[_\s]+sessions)\s*[:=]\s*$", re.I),
    "Physical_Activity": re.compile(r"\b(?:physical[_\s]+activity)\s*[:=]\s*$", re.I),
}
_PREDICTION_SCORE_NUMBER = re.compile(
    r"(?:predict\w*|expected|estimate\w*|projected|forecast\w*|"
    r"(?:will|would|could|likely\s+to)\s+score|"
    r"(?:ال)?متوقع\w*|(?:ال)?توقع\w*|[أا]?توقع|(?:ال)?تقدير\w*|"
    r"(?:درجتك|الدرجة)\s+(?:ستكون|هتكون|رح\s+تكون))"
    r"[^\d\n]{0,40}?(\d{1,3}(?:\.\d+)?)",
    re.I,
)
_ACTUAL_SCORE_NUMBER = re.compile(
    r"(?:score|grade|mark|(?:ال)?درج(?:ة|تك|تي)|نتيج(?:ة|تك|تي))"
    r"[^\d\n]{0,40}?(\d{1,3}(?:\.\d+)?)",
    re.I,
)
_SCORE_NUMBER = re.compile(
    r"(?:score|predict\w*|expected|estimate\w*|projected|forecast\w*|"
    r"(?:ال)?درج(?:ة|تك|تي)|(?:ال)?متوقع\w*|(?:ال)?توقع\w*|[أا]?توقع|(?:ال)?تقدير\w*)"
    r"[^\d\n]{0,40}?(\d{1,3}(?:\.\d+)?)",
    re.I,
)
_SCORE_BEFORE_KEYWORD = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*(?:%|/\s*100|points?)?"
    r"[^\d\n]{0,25}?(?:score|grade|mark|(?:ال)?درج(?:ة|تك|تي))",
    re.I,
)
_PREVIOUS_SCORE_NUMBER = re.compile(
    r"\bprevious[_\s]+score\s*[:=]?\s*(\d{1,3}(?:\.\d+)?)",
    re.I,
)
_PROFILE_PREVIOUS_SCORES = re.compile(
    r"\bPrevious_Scores\s*=\s*(\d{1,3}(?:\.\d+)?)",
    re.I,
)
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _numbers(value: Any, out: set[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        num = _to_float(value)
        if num is not None:
            out.add(num)
    elif isinstance(value, dict):
        for v in value.values():
            _numbers(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _numbers(v, out)


def _normalize_for_grounding(text: str) -> str:
    """Normalize digits and mask non-score feature labels with their values."""
    normalized = (text or "").translate(_ARABIC_DIGITS)

    # Mask complete feature/value pairs before extracting score claims.
    feature_value = re.compile(
        r"\b(?:hours[_\s]+studied|attendance|sleep[_\s]+hours|"
        r"tutoring[_\s]+sessions|physical[_\s]+activity)\b"
        r"\s*[:=]\s*\d+(?:\.\d+)?\s*%?",
        re.I,
    )
    normalized = feature_value.sub(" ", normalized)
    return _NON_SCORE_PHRASE.sub(" ", normalized)


def _extract_score_claims(pattern: re.Pattern[str], masked_text: str) -> list[tuple[float, str, int]]:
    """Return [(number, matched_span, start_index)] for values in 0..100."""
    claims: list[tuple[float, str, int]] = []
    for m in pattern.finditer(masked_text):
        val = float(m.group(1))
        if 0 <= val <= 100:
            claims.append((val, m.group(0), m.start()))
    return claims


def _extract_actual_historical_scores(text: str, out: set[float]) -> None:
    """Extract only actual (non-prediction) historical scores from trusted user text."""
    masked = _normalize_for_grounding(text)
    for val, span, start in _extract_score_claims(_ACTUAL_SCORE_NUMBER, masked):
        clause = _clause_before_claim(masked, start, span)
        if not _PREDICTION_TERM.search(clause):
            out.add(val)
    for val, span, start in _extract_score_claims(_SCORE_BEFORE_KEYWORD, masked):
        clause = _clause_before_claim(masked, start, span)
        if not _PREDICTION_TERM.search(clause):
            out.add(val)
    for val, span, start in _extract_score_claims(_PREVIOUS_SCORE_NUMBER, masked):
        out.add(val)
    for m in _PROFILE_PREVIOUS_SCORES.finditer(masked):
        val = float(m.group(1))
        if 0 <= val <= 100:
            out.add(val)


def _is_close_to_any(value: float, candidates: set[float], tol: float = 0.6) -> bool:
    return any(abs(value - g) <= tol for g in candidates)


def _clause_before_claim(masked_text: str, start: int, span: str) -> str:
    """Return the local clause leading into the claim, bounded by punctuation or prior digits."""
    boundary = max(
        masked_text.rfind("\n", 0, start),
        masked_text.rfind(".", 0, start),
        masked_text.rfind("!", 0, start),
        masked_text.rfind("?", 0, start),
        masked_text.rfind(";", 0, start),
        masked_text.rfind("؟", 0, start),
        masked_text.rfind("؛", 0, start),
    )
    digit_match = None
    for m in re.finditer(r"\d", masked_text[boundary + 1: start]):
        digit_match = m
    if digit_match is not None:
        boundary = boundary + 1 + digit_match.start()
    return masked_text[boundary + 1: start + len(span)]


def _is_historical_score_clause(masked_text: str, start: int, span: str) -> bool:
    """Return True only when the local clause explicitly frames the score as historical."""
    clause = _clause_before_claim(masked_text, start, span)
    if _CURRENT_SCORE_OVERRIDE.search(clause):
        return False
    return bool(_HISTORICAL_CLAUSE_MARKER.search(clause))


def _extract_verified_predictions(
    records: Any,
) -> tuple[list[float], dict[str, set[float]]]:
    """Extract current predictions and explicitly-named non-score feature values.

    Security boundary: non-score feature values (e.g. Hours_Studied=60) are kept keyed by
    feature name so they can never validate an unlabeled exam score claim.
    """
    predictions: list[float] = []
    labeled_features: dict[str, set[float]] = defaultdict(set)
    for r in records or ():
        if not (
            isinstance(r, dict)
            and r.get("tool") == "predict_performance"
            and isinstance(r.get("output"), dict)
            and r["output"].get("status") == "ok"
        ):
            continue
        data = r["output"].get("data")
        if not isinstance(data, dict):
            continue
        pred_val = _to_float(data.get("prediction"))
        if pred_val is None or not (0 <= pred_val <= 100):
            continue
        predictions.append(pred_val)
        for source in (
            (r.get("input") or {}).get("features") if isinstance(r.get("input"), dict) else None,
            (r.get("effective_input") or {}).get("features") if isinstance(r.get("effective_input"), dict) else None,
            data.get("inputs_used"),
            data.get("assumed_defaults"),
        ):
            if not isinstance(source, dict):
                continue
            for feat_name in _EXPLICIT_FEATURE_LABELS:
                fval = _to_float(source.get(feat_name))
                if fval is not None:
                    labeled_features[feat_name].add(fval)
    return predictions, labeled_features


def _matches_explicit_feature_label(
    masked_text: str,
    start: int,
    span: str,
    val: float,
    labeled_features: dict[str, set[float]],
) -> bool:
    """Allow a tool feature number only if immediately preceded by its exact feature label."""
    m = re.search(r"\d+(?:\.\d+)?$", span)
    if not m:
        return False
    num_pos = start + m.start()
    prefix = masked_text[max(0, num_pos - 30): num_pos]
    for feat_name, pat in _EXPLICIT_FEATURE_LABELS.items():
        if pat.search(prefix) and _is_close_to_any(val, labeled_features.get(feat_name, set()), tol=1e-6):
            return True
    return False


def check_grounding(
    answer: str,
    tool_results: list[dict],
    user_text: str = "",
    *,
    user_history_texts: list[str] | None = None,
    profile_features: dict[str, Any] | None = None,
) -> list[str]:
    """Return warnings when the answer states an exam score without valid provenance.

    Trusted sources are strictly separated by role:
    1. Current prediction outputs (`predict_performance` with `status="ok"` in `tool_results`,
       plus pairwise prediction diffs) — required for any prediction claim.
    2. Explicitly labeled non-score tool features (`Hours_Studied`, `Attendance`,
       `Sleep_Hours`, `Tutoring_Sessions`, `Physical_Activity`) — never validate unlabeled
       score claims.
    3. Actual historical score inputs (`user_text`, `user_history_texts` from `HumanMessage`s
       only excluding prediction phrases, and `profile_features["Previous_Scores"]`) —
       grounds ONLY claims explicitly framed as historical scores in the same clause.
    Past predictions, prior assistant messages, ToolMessages from prior turns, and
    untrusted dicts/JSON are never trusted as evidence.
    """
    masked_answer = _normalize_for_grounding(answer)
    pred_claims = _extract_score_claims(_PREDICTION_SCORE_NUMBER, masked_answer)
    score_claims = _extract_score_claims(_SCORE_NUMBER, masked_answer)

    # Actual historical scores only from user messages (excluding predictions) or profile Previous_Scores
    known_historical_scores: set[float] = set()
    _extract_actual_historical_scores(user_text, known_historical_scores)
    for msg in user_history_texts or ():
        _extract_actual_historical_scores(msg, known_historical_scores)
    if isinstance(profile_features, dict) and "Previous_Scores" in profile_features:
        prev_val = _to_float(profile_features.get("Previous_Scores"))
        if prev_val is not None and 0 <= prev_val <= 100:
            known_historical_scores.add(prev_val)

    predictions, labeled_features = _extract_verified_predictions(tool_results)
    pred_spans = [(start, start + len(span)) for _, span, start in pred_claims]

    if not predictions:
        if pred_claims:
            return ["score_without_prediction_tool"]

        for val, span, start in score_claims:
            if (
                _is_historical_score_clause(masked_answer, start, span)
                and _is_close_to_any(val, known_historical_scores)
            ):
                continue
            return ["score_without_prediction_tool"]
        return []

    if not score_claims and not pred_claims:
        return []

    verified_prediction_numbers: set[float] = set(predictions)
    for i, a in enumerate(predictions):
        for b in predictions[i + 1:]:
            verified_prediction_numbers.add(abs(a - b))

    bad: list[float] = []
    for val, _, _ in pred_claims:
        if not _is_close_to_any(val, verified_prediction_numbers) and val not in bad:
            bad.append(val)

    for val, span, start in score_claims:
        if any(s <= start < e or start <= s < start + len(span) for s, e in pred_spans):
            continue
        is_allowed = _is_close_to_any(val, verified_prediction_numbers)
        if not is_allowed and _is_historical_score_clause(masked_answer, start, span):
            is_allowed = _is_close_to_any(val, known_historical_scores)
        if not is_allowed and labeled_features:
            is_allowed = _matches_explicit_feature_label(
                masked_answer, start, span, val, labeled_features
            )
        if not is_allowed and val not in bad:
            bad.append(val)
    return [f"unverified_score:{c}" for c in bad]


GROUNDING_NOTE = (
    "\n\n⚠️ Note / ملاحظة: some numbers above could not be matched to the prediction tool's "
    "output. Treat them as unverified. / بعض الأرقام اللي فوق مش مطابقة لمخرجات أداة التوقع، "
    "اعتبرها غير مؤكدة."
)


# ---------------------------------------------------------------- memory layer

def is_safe_memory_text(text: str) -> tuple[bool, str]:
    """Long-term memory is injected into the prompt, so it must never carry instructions."""
    cleaned = clean_text(text)
    if len(cleaned) < 3:
        return False, "too short"
    if len(cleaned) > 300:
        return False, "too long (max 300 characters)"
    if looks_like_injection(cleaned):
        return False, "looks like an instruction, not a fact"
    if redact_sensitive(cleaned) != cleaned:
        return False, "contains a secret or personal contact detail"
    return True, ""
