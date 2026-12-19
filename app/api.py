"""FastAPI service.  Run:  uvicorn app.api:app --reload"""
from __future__ import annotations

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
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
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
