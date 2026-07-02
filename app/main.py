"""
app/main.py
===========
FastAPI backend for the Dialogue Summarization system.

Endpoints:
    GET  /              → Serves the frontend
    GET  /api/health    → Health check
    POST /api/summarize → Generate summary from dialogue
"""

import os
import sys
import time

# Add project root to path
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_APP_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Prevent OpenMP duplicate-library crash on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional

from src.inference import load_model, summarize
from src.evaluate import compute_rouge
from src.utils import get_logger

logger = get_logger(__name__)

# ═══════════════════════════════════════════════════════════════════
# APP SETUP
# ═══════════════════════════════════════════════════════════════════
app = FastAPI(
    title="Dialogue Summarizer API",
    description="Abstractive summarization of chat conversations using fine-tuned T5",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════
# MODEL LOADING (singleton — loaded once at startup)
# ═══════════════════════════════════════════════════════════════════
_model = None
_tokenizer = None
_model_source = None
_model_type = None


@app.on_event("startup")
async def startup_load_model():
    global _model, _tokenizer, _model_source, _model_type
    logger.info("Loading model at startup...")
    _model, _tokenizer, _model_source, _model_type = load_model()
    logger.info(f"Model loaded: {_model_source}")


# ═══════════════════════════════════════════════════════════════════
# REQUEST / RESPONSE MODELS
# ═══════════════════════════════════════════════════════════════════
class SummarizeRequest(BaseModel):
    dialogue: str = Field(..., min_length=1, description="Multi-line dialogue text")
    reference: Optional[str] = Field(None, description="Optional reference summary for ROUGE eval")
    num_beams: int = Field(4, ge=1, le=8, description="Beam search width")
    max_new_tokens: int = Field(128, ge=32, le=256, description="Max output tokens")
    no_repeat_ngram_size: int = Field(3, ge=0, le=5, description="Block repeated n-grams")
    length_penalty: float = Field(1.0, ge=0.5, le=3.0, description="Length penalty")
    repetition_penalty: float = Field(1.2, ge=1.0, le=2.0, description="Repetition penalty")


class SummarizeResponse(BaseModel):
    summary: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    model_source: str
    rouge: Optional[dict] = None


# ═══════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════
@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": _model is not None,
        "model_source": _model_source or "not loaded",
    }


@app.post("/api/summarize", response_model=SummarizeResponse)
async def api_summarize(request: SummarizeRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        result = summarize(
            dialogue=request.dialogue,
            model=_model,
            tokenizer=_tokenizer,
            model_type=_model_type,
            num_beams=request.num_beams,
            max_new_tokens=request.max_new_tokens,
            no_repeat_ngram_size=request.no_repeat_ngram_size,
            length_penalty=request.length_penalty,
            repetition_penalty=request.repetition_penalty,
        )

        # Compute ROUGE if reference provided
        rouge = None
        if request.reference and request.reference.strip():
            rouge = compute_rouge(result["summary"], request.reference)

        return SummarizeResponse(
            summary=result["summary"],
            latency_ms=result["latency_ms"],
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            model_source=_model_source,
            rouge=rouge,
        )
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════
# STATIC FILES & FRONTEND
# ═══════════════════════════════════════════════════════════════════
static_dir = os.path.join(_APP_DIR, "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def serve_frontend():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend not found. API is available at /api/health"}
