from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Storage
    chroma_path: str = "./data/chroma_db"
    knowledge_collection: str = "upgrade_knowledge"
    error_collection: str = "upgrade_errors"

    # Embeddings
    embedding_model_path: str = "./data/models/all-MiniLM-L6-v2"
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # LLM — direct Anthropic
    llm_backend: str = "anthropic"
    llm_model: str = "claude-sonnet-4-6"
    anthropic_api_key: str = ""

    # LLM — LiteLLM proxy (OpenAI-compatible)
    litellm_api_key: str = ""
    litellm_base_url: str = ""
    litellm_model: str = "claude-sonnet-4-5-20250929"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Retrieval
    n_kb_results: int = 6
    n_error_results: int = 4
    verified_fix_boost: float = 0.2

    log_level: str = "INFO"


settings = Settings()
