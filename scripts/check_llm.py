"""Check that both API keys and model names work, with one tiny call each.

    python -m scripts.check_llm
"""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from app.llm import LLMClient


def main() -> int:
    load_dotenv()
    checks = [("answers", os.getenv("LLM_PROVIDER", "groq"), os.getenv("LLM_MODEL") or None),
              ("judge", os.getenv("JUDGE_PROVIDER", "groq"), os.getenv("JUDGE_MODEL") or None)]
    ok = True
    for role, provider, model in checks:
        client = LLMClient(provider=provider, model=model, cache_path=".cache/check.sqlite",
                           role="judge" if role == "judge" else "answer")
        try:
            out = client.complete("Reply with the single word: OK", "ঠিক আছে?")
            print(f"OK   {role}: {provider} / {client.model} -> {str(out)[:40]!r}")
        except Exception as e:  # show the provider's own message
            ok = False
            print(f"FAIL {role}: {provider} / {client.model}\n     {type(e).__name__}: {str(e)[:400]}")
    if not ok:
        print("\nFix: check the key in .env, or set LLM_MODEL / JUDGE_MODEL in .env to a model your "
              "account lists (Groq: console.groq.com/docs/models, Gemini: ai.google.dev/gemini-api/docs/models).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
