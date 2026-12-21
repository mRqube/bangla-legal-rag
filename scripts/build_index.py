"""Build the on-disk index (chunks + ChromaDB) for one or more configs.

    python -m scripts.build_index --config baseline improved
    python -m scripts.build_index --all
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from app.configs import CONFIGS, get_config
from app.ingest import load_directory
from app.retriever import build_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["baseline", "improved"])
    ap.add_argument("--all", action="store_true", help="every config (shared indexes built once)")
    ap.add_argument("--docs", default="data/raw")
    ap.add_argument("--index-root", default="indexes")
    ap.add_argument("--skip-existing", action="store_true", help="keep indexes that are already built")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    pages = load_directory(args.docs)
    names = list(CONFIGS) if args.all else args.config
    built: set[str] = set()
    for name in names:
        cfg = get_config(name)
        d = Path(args.index_root) / cfg.index_key()
        if args.skip_existing and (d / "chunks.jsonl").exists() and (not cfg.use_dense or (d / "chroma").exists()):
            print(f"{name}: index exists, skipped ({d})")
            built.add(cfg.index_key())
            continue
        if cfg.index_key() in built:
            print(f"{name}: shares index {cfg.index_key()}")
            continue
        d = build_index(cfg, pages, args.index_root)
        built.add(cfg.index_key())
        print(f"{name}: built {d}")


if __name__ == "__main__":
    main()
