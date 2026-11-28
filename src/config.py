"""Shared configuration and constants.

Loads environment variables from `.env` and exposes shared constants used by every
part of the project. Other modules should import from here instead of reading
os.environ directly.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)  # load .env variables into os.environ

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DOCUMENTS_DIR = DATA_DIR / "documents"
GRAPH_SEED_DIR = DATA_DIR / "graph_seed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --- Agent constants ---------------------------------------------------------
MAX_ITERATIONS = 5            # hard limit on tool-calling rounds (course requirement)
MAX_TOOL_CALLS_PER_ITER = 4   # cap on tool calls inside ONE LLM reply
TOOL_TIMEOUT_S = _env_int("TOOL_TIMEOUT_S", 60)
USE_MOCK_TOOLS = _env_bool("USE_MOCK_TOOLS", False)

# --- LLM (provider is changeable from .env) -----------------------------------
# One of: ollama | openai | anthropic | google
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()          # empty -> provider default
LLM_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.1)    # low = reliable tool arguments
LLM_TIMEOUT_S = _env_int("LLM_TIMEOUT_S", 180)
LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 2)
LLM_RETRY_BACKOFF_S = _env_float("LLM_RETRY_BACKOFF_S", 1.5)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Qwen3 "thinking" can be very slow on a laptop. "/no_think" switches it off.
LLM_NO_THINK = _env_bool("LLM_NO_THINK", True)

# --- Neo4j -------------------------------------------------------------------
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# --- ChromaDB / embeddings ----------------------------------------------------
_chroma_path = Path(os.getenv("CHROMA_PATH", "chroma_db"))
CHROMA_PATH = _chroma_path if _chroma_path.is_absolute() else PROJECT_ROOT / _chroma_path
CHROMA_COLLECTION = "study_guides"
# Single source of truth: used by build_index.py (ingestion) AND vector_tool.py (query).
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

# --- Users, sessions and long-term memory (SQLite) ----------------------------
_app_db = Path(os.getenv("APP_DB_PATH", "data/app.db"))
APP_DB_PATH = _app_db if _app_db.is_absolute() else PROJECT_ROOT / _app_db
HISTORY_MESSAGES = _env_int("HISTORY_MESSAGES", 12)      # past messages sent to the LLM
MEMORY_TOP_K = _env_int("MEMORY_TOP_K", 4)               # long-term memories injected per turn
MEMORY_MAX_PER_USER = _env_int("MEMORY_MAX_PER_USER", 200)
MEMORY_MIN_SCORE = _env_float("MEMORY_MIN_SCORE", 0.30)  # cosine similarity threshold
MEMORY_LLM_EXTRACT = _env_bool("MEMORY_LLM_EXTRACT", False)  # extra LLM call after each turn

# --- Auth ---------------------------------------------------------------------
MIN_PASSWORD_LEN = 8
MAX_LOGIN_ATTEMPTS = _env_int("MAX_LOGIN_ATTEMPTS", 5)
LOCKOUT_SECONDS = _env_int("LOCKOUT_SECONDS", 300)

# --- Guardrails ---------------------------------------------------------------
MAX_INPUT_CHARS = _env_int("MAX_INPUT_CHARS", 2000)
RATE_LIMIT_PER_MIN = _env_int("RATE_LIMIT_PER_MIN", 20)

# --- Logging ------------------------------------------------------------------
AGENT_LOG_FILE = LOGS_DIR / "agent.log"
