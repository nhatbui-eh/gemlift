"""Settings — env vars, paths, model names."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"

# LLM
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")

# Embeddings — defaults to local path to avoid corporate proxy SSL issues
_default_embedding_model = str(DATA_DIR / "models" / "all-MiniLM-L6-v2")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", _default_embedding_model)

# Vector store
CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", str(DATA_DIR / "chroma_db"))
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "gemlift")

# Splitter
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval
RETRIEVAL_K: int = int(os.getenv("RETRIEVAL_K", "5"))

# Evaluation
EVAL_DATASET_PATH: str = os.getenv(
    "EVAL_DATASET_PATH", str(DATA_DIR / "eval" / "questions.json")
)
EVAL_RESULTS_DIR: str = os.getenv(
    "EVAL_RESULTS_DIR", str(DATA_DIR / "eval" / "results")
)
