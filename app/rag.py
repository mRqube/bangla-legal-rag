from __future__ import annotations

import logging
import re
import time

from .configs import PipelineConfig
from .prompts import ABSTAIN, build_messages, is_abstention, parse_citations
from .retriever import Retriever, load_retriever

log = logging.getLogger("rag")


class RAGPipeline:
    def __init__(self, cfg: PipelineConfig, retriever: Retriever, llm):
        self.cfg, self.retriever, self.llm = cfg, retriever, llm

    @classmethod
    def load(cls, cfg: PipelineConfig, index_root: str = "indexes", llm=None) -> "RAGPipeline":
        from .llm import LLMClient

        return cls(cfg, load_retriever(cfg, index_root), llm or LLMClient())

    def answer(self, question: str) -> dict:
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(question)
        t1 = time.perf_counter()
        if not chunks:
            raw = ABSTAIN
        else:
            system, user = build_messages(question, chunks, self.cfg.prompt)
            raw = self.llm.complete(system, user)
        t2 = time.perf_counter()
        log.info("retrieval %.1fs, LLM %.1fs", t1 - t0, t2 - t1)
        cited, cited_pages = parse_citations(raw, chunks, self.cfg.prompt)
        return {
            "question": question,
            "answer": raw,
            "answer_text": re.sub(r"[\[【][০-৯0-9,\s]+[\]】]", "", raw).strip(),
            "abstained": is_abstention(raw),
            "cited_pages": sorted(cited_pages),
            "citations": [
                {"label": c.cite_label(), "source": c.source, "pages": c.pages,
                 "section": c.section, "title": c.title, "snippet": c.text[:300]}
                for c in cited
            ],
            "retrieved": [
                {"chunk_id": c.chunk_id, "source": c.source, "pages": c.pages, "section": c.section}
                for c in chunks
            ],
            "config": self.cfg.name,
            "timings": {"retrieval_s": round(t1 - t0, 1), "llm_s": round(t2 - t1, 1)},
        }
