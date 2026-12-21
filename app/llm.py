"""Free-tier LLM client: Groq (gpt-oss-120b by default) or Google Gemini Flash, through LangChain.

Free tiers have small per-minute and per-day quotas, so every call is
* throttled to a requests-per-minute budget,
* retried with backoff on rate-limit errors,
* cached on disk, so re-running an evaluation costs no quota for unchanged prompts.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

# Free-tier models change often: Groq shut down llama-3.3-70b-versatile on 2026-08-16.
# Override with LLM_MODEL / JUDGE_MODEL in .env; `python -m scripts.check_llm` tests both.
DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "gemini": "gemini-flash-latest"}


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None, rpm: int | None = None,
                 temperature: float = 0.0, cache_path: str | Path = ".cache/llm.sqlite"):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).lower()
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS[self.provider]
        self.rpm = rpm or int(os.getenv("LLM_RPM", "25"))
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

                self._llm = ChatGroq(model=self.model, temperature=self.temperature, max_retries=0,
                                     reasoning_format="hidden" if "gpt-oss" in self.model else None)
            elif self.provider == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI

                self._llm = ChatGoogleGenerativeAI(model=self.model, temperature=self.temperature,
                                                   max_retries=0)
            else:
                raise ValueError(f"unknown provider {self.provider}")
        return self._llm

    def _throttle(self) -> None:
        with self._lock:
            wait = 60.0 / self.rpm - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        key = hashlib.sha256(json.dumps([self.provider, self.model, self.temperature, system, user],
                                        ensure_ascii=False).encode()).hexdigest()
        row = self._db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        if row:
            return row[0]

        delay = 5.0
        for attempt in range(6):
            self._throttle()
            try:
                resp = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
                break
            except Exception as e:  # provider SDKs raise different classes for 429
                msg = str(e).lower()
                if any(s in msg for s in ("429", "rate", "quota", "resource_exhausted", "503")):
                    log.warning("rate limited (attempt %d), sleeping %.0fs: %s", attempt + 1, delay, e)
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise
        else:
            raise RuntimeError("LLM still rate-limited after retries (daily quota used up?)")

        content = resp.content
        if isinstance(content, list):  # Gemini can return content parts
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        text = str(content).strip()
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, text))
            self._db.commit()
        return text
