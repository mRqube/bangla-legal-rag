"""Pipeline configurations: one baseline, a chain of ablations, and the final improved pipeline.

Each step changes one thing, so the evaluation report shows what each improvement is worth.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace


# Bump when ingestion changes, so --skip-existing rebuilds stale indexes.
INDEX_VERSION = 2


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    # chunking
    chunker: str = "fixed"  # "fixed" (per-page character splitter) | "section" (ধারা-aware)
    chunk_size: int = 1000
    chunk_overlap: int = 100
    normalize_text: bool = False
    drop_toc: bool = False
    # retrieval
    use_dense: bool = True
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    query_prefix: str = ""
    passage_prefix: str = ""
    use_bm25: bool = False
    bm25_stem: bool = False
    use_rerank: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    fetch_k: int = 20
    k: int = 4
    # generation
    prompt: str = "baseline"  # "baseline" | "strict"

    def index_key(self) -> str:
        """Configs that chunk and embed the same way share one on-disk index."""
        emb = re.sub(r"[^a-zA-Z0-9]+", "_", self.embedding_model) if self.use_dense else "nodense"
        return (f"v{INDEX_VERSION}-{self.chunker}{self.chunk_size}-o{self.chunk_overlap}"
                f"-n{int(self.normalize_text)}-t{int(self.drop_toc)}-{emb}")

    def to_dict(self) -> dict:
        return asdict(self)


# What a typical tutorial does: per-page character chunks, a small multilingual embedder, top-4.
BASELINE = PipelineConfig(name="baseline")

V1_SECTION = replace(BASELINE, name="v1_section", chunker="section", chunk_size=1200,
                     normalize_text=True, drop_toc=True)
V2_EMBED = replace(V1_SECTION, name="v2_bge_m3", embedding_model="BAAI/bge-m3")
V3_HYBRID = replace(V2_EMBED, name="v3_hybrid", use_bm25=True, bm25_stem=True)
V4_RERANK = replace(V3_HYBRID, name="v4_rerank", use_rerank=True, k=5)
IMPROVED = replace(V4_RERANK, name="improved", prompt="strict")

# Lighter alternative to bge-m3 (~2.3 GB) for slow laptops; e5 needs its prefixes.
LIGHT = replace(IMPROVED, name="improved_light", embedding_model="intfloat/multilingual-e5-base",
                query_prefix="query: ", passage_prefix="passage: ",
                reranker_model="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

# Keyword-only pair: no model downloads, no API calls. A quick check that runs anywhere.
KW_BASELINE = replace(BASELINE, name="kw_baseline", use_dense=False, use_bm25=True, bm25_stem=False)
KW_IMPROVED = replace(V3_HYBRID, name="kw_improved", use_dense=False)

CONFIGS = {c.name: c for c in [BASELINE, V1_SECTION, V2_EMBED, V3_HYBRID, V4_RERANK, IMPROVED, LIGHT,
                                KW_BASELINE, KW_IMPROVED]}


def get_config(name: str) -> PipelineConfig:
    try:
        return CONFIGS[name]
    except KeyError:
        raise SystemExit(f"Unknown config '{name}'. Choose from: {', '.join(CONFIGS)}")
