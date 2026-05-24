"""FastAPI inference server for Quill Pilot.

Run:
    uvicorn server.main:app --host 127.0.0.1 --port 8765

Environment variables:
    QUILL_CHECKPOINT   path to .pt file (default: models_archive/v1_baseline/final.pt)
    QUILL_TOKENIZER    path to tokenizer.json (default: alongside the checkpoint)
    QUILL_DEVICE       "auto" (default), "cuda", or "cpu"

Endpoints:
    GET  /health        server + model metadata
    POST /suggest       {"prefix": "...", "max_new_tokens": 30, "temperature": 0.8, "top_k": 40}
                        -> {"suggestion": "...", "tokens_generated": N, "ms": X, "truncated_prefix": bool}
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure repo root is on path so `from src.*` imports work
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from server.generator import TextGenerator


# ------------------------------------------------------------------------- #
# Configuration (env vars with sensible defaults)
# ------------------------------------------------------------------------- #

DEFAULT_CHECKPOINT = REPO_ROOT / "models_archive" / "v1_baseline" / "final.pt"
DEFAULT_TOKENIZER = REPO_ROOT / "models_archive" / "v1_baseline" / "tokenizer.json"

CHECKPOINT = Path(os.environ.get("QUILL_CHECKPOINT", str(DEFAULT_CHECKPOINT)))

_tok_env = os.environ.get("QUILL_TOKENIZER", "").strip()
if _tok_env:
    TOKENIZER = Path(_tok_env)
else:
    # Look next to the checkpoint first; fall back to data/processed.
    candidate = CHECKPOINT.parent / "tokenizer.json"
    TOKENIZER = candidate if candidate.exists() else REPO_ROOT / "data" / "processed" / "tokenizer.json"

DEVICE = os.environ.get("QUILL_DEVICE", "auto")


# ------------------------------------------------------------------------- #
# Request / response schemas
# ------------------------------------------------------------------------- #


class SuggestRequest(BaseModel):
    prefix: str = Field(..., description="Text preceding the cursor")
    max_new_tokens: int = Field(30, ge=1, le=256)
    temperature: float = Field(0.85, gt=0.0, le=2.0)
    top_k: int = Field(0, ge=0, le=200, description="0 disables; top_p handles filtering")
    top_p: float = Field(0.92, ge=0.0, le=1.0, description="Nucleus sampling cutoff")
    repetition_penalty: float = Field(1.25, ge=1.0, le=2.0)
    repetition_window: int = Field(96, ge=0, le=512)
    stop_at_eot: bool = Field(True, description="Stop on <|endoftext|> token")
    apply_wiki_stops: bool = Field(True, description="Truncate if output drifts into Wikipedia-article patterns")


class SuggestResponse(BaseModel):
    suggestion: str
    tokens_generated: int
    ms: float
    truncated_prefix: bool
    stop_reason: str


# ------------------------------------------------------------------------- #
# App lifespan — load model once on startup
# ------------------------------------------------------------------------- #

GEN: TextGenerator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global GEN
    print(f"[quill-pilot] loading checkpoint: {CHECKPOINT}")
    print(f"[quill-pilot] loading tokenizer:  {TOKENIZER}")
    print(f"[quill-pilot] device target:      {DEVICE}")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
    if not TOKENIZER.exists():
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER}")

    GEN = TextGenerator(CHECKPOINT, TOKENIZER, device=DEVICE)
    meta = GEN.info()
    print(f"[quill-pilot] ready — {meta['params']:,} params, "
          f"trained {meta['trained_steps']:,} steps, device={meta['device']}")
    yield
    # No teardown required — PyTorch releases on process exit.


app = FastAPI(
    title="Quill Pilot",
    version="0.1.0",
    description="Local transformer-based text suggestion server for Obsidian.",
    lifespan=lifespan,
)

# CORS — Obsidian plugin runs inside Electron; allow any origin on localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------- #
# Routes
# ------------------------------------------------------------------------- #


@app.get("/health")
def health():
    if GEN is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", **GEN.info()}


@app.post("/suggest", response_model=SuggestResponse)
def suggest(req: SuggestRequest) -> SuggestResponse:
    if GEN is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    result = GEN.generate(
        prefix=req.prefix,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        repetition_window=req.repetition_window,
        stop_at_eot=req.stop_at_eot,
        apply_wiki_stops=req.apply_wiki_stops,
    )
    return SuggestResponse(**result)
