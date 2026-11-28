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
    # 9+ digits in a row (spaces/dashes allowed between digits) = a phone number
    (re.compile(r"(?<!\d)\+?\d(?:[\s\-]?\d){8,}(?!\d)"), "[REDACTED_PHONE]"),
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

_SCORE_NUMBER = re.compile(
    r"(?:score|predict\w*|expected|estimate\w*|درجة|الدرجة|درجتك|متوقع\w*|توقع\w*)"
    r"[^\d\n]{0,40}?(\d{1,3}(?:\.\d+)?)",
    re.I,
)
_ANY_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _numbers(value: Any, out: set[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        out.add(float(value))
    elif isinstance(value, dict):
        for v in value.values():
            _numbers(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _numbers(v, out)


def check_grounding(answer: str, tool_results: list[dict], user_text: str = "") -> list[str]:
    """Return warnings when the answer states an exam score that no tool produced.

    A number is "grounded" if it is a model prediction, the difference between two
    predictions, a value the student gave (tool input / message), or the unit-style
    values in the tool input.  Warnings are advisory: the answer is not rewritten,
    a note is appended by the output guard.

    IMPORTANT: We only flag numbers if `predict_performance` was actually called in
    this turn. If no prediction tool ran, we do NOT append the unverified note —
    the LLM is simply recalling known facts from history, which is correct behaviour.
    """
    # Short-circuit: if no prediction tool was called this turn, nothing to verify
    prediction_calls = [
        r for r in tool_results
        if r.get("tool") == "predict_performance" and r.get("output", {}).get("status") == "ok"
    ]
    if not prediction_calls:
        return []

    text = (answer or "").translate(_ARABIC_DIGITS)
    claimed = [float(m.group(1)) for m in _SCORE_NUMBER.finditer(text)
               if 0 <= float(m.group(1)) <= 100]
    if not claimed:
        return []

    predictions: list[float] = []
    allowed: set[float] = set()
    for r in prediction_calls:
        out = r.get("output") or {}
        if out.get("status") == "ok":
            predictions.append(float(out["data"]["prediction"]))
        _numbers(r.get("input"), allowed)
        _numbers(r.get("effective_input"), allowed)
    allowed.update(float(n) for n in _ANY_NUMBER.findall(user_text.translate(_ARABIC_DIGITS)))
    allowed.update(predictions)
    for i, a in enumerate(predictions):
        for b in predictions[i + 1:]:
            allowed.add(abs(a - b))

    if not predictions:
        return ["score_without_prediction_tool"]
    bad = [c for c in claimed if all(abs(c - g) > 0.6 for g in allowed)]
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
