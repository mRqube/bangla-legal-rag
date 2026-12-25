"""FastAPI service.  Run:  uvicorn app.api:app --reload"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .configs import get_config
from .rag import RAGPipeline

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(name)s: %(message)s")
for noisy in ("httpx", "sentence_transformers", "chromadb"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        import torch
        torch.set_num_threads(os.cpu_count() or 4)
    except ImportError:
        pass
    cfg = get_config(os.getenv("PIPELINE_CONFIG", "improved"))
    STATE["pipeline"] = RAGPipeline.load(cfg, os.getenv("INDEX_ROOT", "indexes"))
    yield
    STATE.clear()


app = FastAPI(title="বাংলা আইনি নথি সহকারী (Bangla Legal RAG)", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)


@app.post("/ask")
async def ask(req: AskRequest) -> dict:
    try:
        return await run_in_threadpool(STATE["pipeline"].answer, req.question.strip())
    except RuntimeError as e:  # quota exhausted
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/health")
def health() -> dict:
    p = STATE.get("pipeline")
    return {"ok": p is not None, "config": p.cfg.name if p else None,
            "chunks": len(p.retriever.chunks) if p else 0}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
