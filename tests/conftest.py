"""Shared fixtures for all test levels."""
import os
import pytest
from pathlib import Path


@pytest.fixture
def tmp_chroma_path(tmp_path):
    """Temporary ChromaDB path, cleaned up after test."""
    yield str(tmp_path / "test_chroma")


@pytest.fixture
def sample_doc():
    return {
        "url": "https://example.com/rails-upgrade",
        "content": (
            "# Upgrading Rails\n\n"
            "## From 7.0 to 7.1\n\n"
            "This guide covers upgrading from Rails 7.0 to 7.1.\n\n"
            "### Breaking Changes\n\n"
            "- ActiveRecord now requires explicit column types.\n"
            "- The `config.load_defaults` value must be `7.1`.\n\n"
            "```ruby\n# config/application.rb\nconfig.load_defaults 7.1\n```\n"
        ),
        "metadata": {"source": "https://example.com/rails-upgrade", "crawled_at": "2024-01-01T00:00:00Z"},
    }


@pytest.fixture
def sample_error_doc():
    return {
        "library": "rails",
        "from_version": "7.0",
        "to_version": "7.1",
        "error_message": "NameError: uninitialized constant ActiveRecord::Base::ConnectionNotEstablished",
        "context_code": "# Gemfile\ngem 'rails', '7.1.0'",
        "fix_applied": "Add `require 'active_record/connection_adapters/abstract_adapter'`",
        "fix_worked": True,
    }


# ---------------------------------------------------------------------------
# Real component fixtures (used by integration + e2e tests)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def real_embedding_fn():
    """Real SentenceTransformer embedding function — loaded once per session."""
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    from gemlift.config import settings

    model = settings.embedding_model_path
    if not Path(model).exists():
        model = settings.embedding_model_name
    return SentenceTransformerEmbeddingFunction(model_name=model)


@pytest.fixture
def real_llm():
    """
    Real LLM fixture — prefers LiteLLM proxy, falls back to direct Anthropic.

    Priority:
      1. LITELLM_API_KEY + LITELLM_BASE_URL  → ChatOpenAI pointed at LiteLLM proxy
      2. ANTHROPIC_API_KEY                   → ChatAnthropic (direct)
      3. Neither set                         → skip
    """
    from gemlift.config import settings

    litellm_key = os.environ.get("LITELLM_API_KEY", settings.litellm_api_key)
    litellm_url = os.environ.get("LITELLM_BASE_URL", settings.litellm_base_url)
    litellm_model = os.environ.get("LITELLM_MODEL", settings.litellm_model)

    if litellm_key and litellm_url:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=litellm_model,
            api_key=litellm_key,
            base_url=litellm_url.rstrip("/") + "/v1",
        )

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", settings.anthropic_api_key)
    if anthropic_key:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=settings.llm_model, api_key=anthropic_key)

    pytest.skip("No LLM credentials set — set LITELLM_API_KEY+LITELLM_BASE_URL or ANTHROPIC_API_KEY")


# ---------------------------------------------------------------------------
# Unit-level mock fixtures (used only by unit tests)
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_embedder():
    from unittest.mock import MagicMock
    import numpy as np
    embedder = MagicMock()
    embedder.embed.return_value = [[0.1] * 384, [0.2] * 384]
    embedder.embed_query.return_value = [0.1] * 384
    return embedder


@pytest.fixture
def mock_llm():
    from unittest.mock import MagicMock
    llm = MagicMock()
    response = MagicMock()
    response.content = "Step 1: Update Gemfile. Step 2: Run bundle update."
    llm.invoke.return_value = response
    return llm
