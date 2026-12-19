"""Ask one question from the terminal.

    python -m scripts.ask "বছরে কত দিন উৎসব ছুটি পাওয়া যায়?" --config improved
"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

from app.configs import get_config
from app.rag import RAGPipeline


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--config", default="improved")
    ap.add_argument("--index-root", default="indexes")
    args = ap.parse_args()

    res = RAGPipeline.load(get_config(args.config), args.index_root).answer(args.question)
    print("\n" + res["answer"] + "\n")
    for c in res["citations"]:
        print(f"  • {c['label']}" + (f" — {c['title']}" if c["title"] else ""))


if __name__ == "__main__":
    main()
