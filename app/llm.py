"""Free-tier LLM client: Groq (gpt-oss-120b answers, Qwen judge by default) or Google Gemini,
through LangChain.

Free tiers are small (Groq free plan, Dec 2026: 10 requests/min, 100 requests/day, 8K tokens/min
per model), so every call is
* throttled to a requests-per-minute budget,
* given a timeout, so a stuck request can't hang the run,
* retried after the wait the provider asks for on per-minute limits,
* stopped with DailyLimitReached on per-day limits (re-run later; nothing is lost),
* cached on disk, so re-running costs no quota for prompts already answered.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

# Free-tier models change often: Groq shut down llama-3.3-70b-versatile on 2026-08-16.
# A comma-separated list means "first one that exists". Override in .env (LLM_MODEL, JUDGE_MODEL);
# `python -m scripts.check_llm` tests both.
DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "gemini": "gemini-flash-latest"}
DEFAULT_JUDGE_MODELS = {"groq": "qwen/qwen3.8-27b,qwen/qwen3.6-27b,openai/gpt-oss-20b",
                        "gemini": "gemini-flash-latest"}
TIMEOUT_S = 120


class DailyLimitReached(RuntimeError):
    """The provider's per-day quota is used up. Progress is cached; run again later."""


_WAIT = re.compile(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", re.I)
_DAILY = ("per day", "(rpd)", "(tpd)", "perday", "daily")
_MODEL_GONE = ("model_not_found", "does not exist", "decommissioned", "not found", "no longer supported")
_TRANSIENT = ("429", "rate limit", "rate_limit", "quota", "resource_exhausted", "503", "overloaded",
              "timeout", "timed out", "temporarily", "500 ", "502", "connection")


def parse_wait(msg: str) -> float | None:
    """Seconds the provider asks us to wait, from '... Please try again in 1m7.5s'."""
    m = _WAIT.search(msg)
    if not m or not any(m.groups()):
        return None
    h, mi, s = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + s


def is_daily_limit(msg: str) -> bool:
    low = msg.lower()
    return any(s in low for s in _DAILY)


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None, rpm: int | None = None,
                 temperature: float = 0.0, cache_path: str | Path = ".cache/llm.sqlite",
                 role: str = "answer"):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).lower()
        defaults = DEFAULT_JUDGE_MODELS if role == "judge" else DEFAULT_MODELS
        self.candidates = [m.strip() for m in (model or defaults[self.provider]).split(",") if m.strip()]
        self.model = self.candidates[0]
        self.rpm = rpm or int(os.getenv("LLM_RPM", "8"))
        self.temperature = temperature
        self._llm = None
        self._last = 0.0
        self._lock = threading.Lock()
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(cache_path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")

    @property
    def llm(self):
        if self._llm is None:
            if self.provider == "groq":
                from langchain_groq import ChatGroq

                reasoning = any(t in self.model for t in ("gpt-oss", "qwen"))
                effort = os.getenv("LLM_REASONING_EFFORT") if "gpt-oss" in self.model else None
                self._llm = ChatGroq(model=self.model, temperature=self.temperature, max_retries=0,
                                     timeout=TIMEOUT_S, reasoning_format="hidden" if reasoning else None,
                                     reasoning_effort=effort or None)
            elif self.provider == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI

                self._llm = ChatGoogleGenerativeAI(model=self.model, temperature=self.temperature,
                                                   max_retries=0, timeout=TIMEOUT_S)
            else:
                raise ValueError(f"unknown provider {self.provider}")
        return self._llm

    def _next_model(self) -> bool:
        i = self.candidates.index(self.model)
        if i + 1 >= len(self.candidates):
            return False
        log.warning("model %s unavailable, switching to %s", self.model, self.candidates[i + 1])
        self.model, self._llm = self.candidates[i + 1], None
        return True

    def _throttle(self) -> None:
        with self._lock:
            wait = 60.0 / self.rpm - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def _key(self, system: str, user: str) -> str:
        parts = [self.provider, self.model, self.temperature, system, user]
        effort = os.getenv("LLM_REASONING_EFFORT") if "gpt-oss" in self.model else None
        if effort:  # keep fast-mode answers apart from the evaluated ones
            parts.append(f"effort={effort}")
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        row = self._db.execute("SELECT v FROM cache WHERE k=?", (self._key(system, user),)).fetchone()
        if row:
            return row[0]

        attempt = 0
        while True:
            self._throttle()
            try:
                resp = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
                break
            except Exception as e:  # provider SDKs raise different classes
                msg = str(e)
                low = msg.lower()
                if any(s in low for s in _MODEL_GONE) and "rate" not in low and self._next_model():
                    continue
                if is_daily_limit(msg):
                    wait = parse_wait(msg)
                    hint = f" Try again in about {int(wait // 60)} minutes." if wait else ""
                    raise DailyLimitReached(f"{self.provider}/{self.model}: daily free limit reached.{hint}") from e
                attempt += 1
                if attempt > 8 or not any(s in low for s in _TRANSIENT):
                    raise
                wait = min(parse_wait(msg) or 5.0 * 2 ** (attempt - 1), 180.0) + 1.0
                log.warning("%s/%s busy (attempt %d), waiting %.0fs: %s",
                            self.provider, self.model, attempt, wait, msg[:160])
                time.sleep(wait)

        content = resp.content
        if isinstance(content, list):  # Gemini can return content parts
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        text = re.sub(r"<think>.*?</think>", "", str(content), flags=re.S).strip()
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (self._key(system, user), text))
            self._db.commit()
        return text
