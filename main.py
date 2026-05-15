"""
FastAPI service for the SHL conversational assessment recommender.

Endpoints:
  GET  /health   — readiness check (HTTP 200, {"status": "ok"})
  POST /chat     — stateless multi-turn conversation
"""

import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()  # picks up .env for local dev; no-op in production

import catalog  # noqa: E402  (import after load_dotenv so env is set)
from agent import process_chat  # noqa: E402
from models import ChatRequest, ChatResponse  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Warming up catalog and TF-IDF index…")
    catalog.get_catalog()          # triggers _ensure_loaded() → builds everything
    logger.info("Catalog ready: %d items", len(catalog.get_catalog()))
    yield


app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for selecting SHL Individual Test Solutions.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return process_chat(request.messages)
