"""Dense (ChromaDB) + BM25 retrieval, reciprocal-rank fusion and cross-encoder reranking."""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

from .chunking import make_chunks
from .configs import PipelineConfig
from .normalize import normalize, tokenize
from .schema import Chunk, Page

log = logging.getLogger(__name__)


# --- embeddings ---------------------------------------------------------------------------
def make_embeddings(cfg: PipelineConfig):
    from langchain_core.embeddings import Embeddings
    from langchain_huggingface import HuggingFaceEmbeddings

    base = HuggingFaceEmbeddings(model_name=cfg.embedding_model,
                                 encode_kwargs={"normalize_embeddings": True})
    if not (cfg.query_prefix or cfg.passage_prefix):
        return base

    class Prefixed(Embeddings):  # e5-style models expect "query: " / "passage: "
        def embed_documents(self, texts):
            return base.embed_documents([cfg.passage_prefix + t for t in texts])

        def embed_query(self, text):
            return base.embed_query(cfg.query_prefix + text)

    return Prefixed()


# --- indexes ------------------------------------------------------------------------------
class DenseIndex:
    def __init__(self, persist_dir: Path, embedding, collection: str = "chunks"):
        from langchain_chroma import Chroma

        self.store = Chroma(collection_name=collection, embedding_function=embedding,
                            persist_directory=str(persist_dir),
                            collection_metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[Chunk], batch: int = 64) -> None:
        for i in range(0, len(chunks), batch):
            b = chunks[i:i + batch]
            self.store.add_texts([c.text for c in b], metadatas=[{"chunk_id": c.chunk_id} for c in b],
                                 ids=[c.chunk_id for c in b])
            log.info("embedded %d/%d", min(i + batch, len(chunks)), len(chunks))

    def search(self, query: str, n: int, by_id: dict[str, Chunk]) -> list[tuple[Chunk, float]]:
        res = self.store.similarity_search_with_score(query, k=n)
        return [(by_id[d.metadata["chunk_id"]], 1.0 - float(dist)) for d, dist in res]


class BM25Index:
    def __init__(self, chunks: list[Chunk], stem: bool = True):
        from rank_bm25 import BM25Okapi

        self.chunks, self.stem = chunks, stem
        self.bm25 = BM25Okapi([tokenize(c.text, stem_tokens=stem) or ["_"] for c in chunks])

    def search(self, query: str, n: int) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(tokenize(query, stem_tokens=self.stem, expand=self.stem))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


class Reranker:
    def __init__(self, model_name: str, max_length: int | None = None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=max_length or int(os.getenv("RERANK_MAX_LENGTH", "512")))

    def rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]:
        if not chunks:
            return chunks
        scores = self.model.predict([(query, c.text) for c in chunks])
        return [c for _, c in sorted(zip(scores, chunks), key=lambda x: float(x[0]), reverse=True)]


def rrf(ranked_lists: list[list[Chunk]], k: int = 60) -> list[Chunk]:
    """Reciprocal rank fusion: robust way to merge rankings whose scores aren't comparable."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for lst in ranked_lists:
        for rank, c in enumerate(lst, start=1):
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id[c.chunk_id] = c
    return [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]


class Retriever:
    def __init__(self, cfg: PipelineConfig, chunks: list[Chunk], dense: DenseIndex | None = None,
                 bm25: BM25Index | None = None, reranker: Reranker | None = None):
        self.cfg, self.chunks = cfg, chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.dense, self.bm25, self.reranker = dense, bm25, reranker
        self.rerank_top = int(os.getenv("RERANK_CANDIDATES", str(cfg.fetch_k)))
        if not (dense or bm25):
            raise ValueError("Retriever needs a dense index, a BM25 index, or both")

    def retrieve(self, query: str, k: int | None = None) -> list[Chunk]:
        k = k or self.cfg.k
        q = normalize(query) if self.cfg.normalize_text else query
        wide = self.bm25 is not None and self.dense is not None or self.reranker is not None
        n = max(self.cfg.fetch_k, k) if wide else k
        lists = []
        if self.dense:
            lists.append([c for c, _ in self.dense.search(q, n, self.by_id)])
        if self.bm25:
            lists.append([c for c, _ in self.bm25.search(q, n)])
        cands = lists[0] if len(lists) == 1 else rrf(lists)
        if self.reranker:
            cands = self.reranker.rerank(q, cands[: self.rerank_top])
        return cands[:k]


# --- build / load -------------------------------------------------------------------------
def index_dir(root: str | Path, cfg: PipelineConfig) -> Path:
    return Path(root) / cfg.index_key()


def build_index(cfg: PipelineConfig, pages: list[Page], root: str | Path) -> Path:
    d = index_dir(root, cfg)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    chunks = make_chunks(pages, cfg)
    with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    (d / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    log.info("%s: %d chunks", cfg.index_key(), len(chunks))
    if cfg.use_dense:
        DenseIndex(d / "chroma", make_embeddings(cfg)).add(chunks)
    return d


def load_chunks(d: Path) -> list[Chunk]:
    with open(d / "chunks.jsonl", encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f]


def load_retriever(cfg: PipelineConfig, root: str | Path) -> Retriever:
    d = index_dir(root, cfg)
    if not (d / "chunks.jsonl").exists():
        raise SystemExit(f"No index for '{cfg.name}' at {d}. Run: python -m scripts.build_index "
                         f"--config {cfg.name}")
    chunks = load_chunks(d)
    dense = DenseIndex(d / "chroma", make_embeddings(cfg)) if cfg.use_dense else None
    bm25 = BM25Index(chunks, stem=cfg.bm25_stem) if cfg.use_bm25 else None
    reranker = Reranker(cfg.reranker_model) if cfg.use_rerank else None
    return Retriever(cfg, chunks, dense, bm25, reranker)
