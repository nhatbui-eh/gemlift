"""Shared test fixtures."""

import os
import tempfile

import pytest
from langchain_core.documents import Document


@pytest.fixture
def sample_docs():
    """Sample documents for testing."""
    return [
        Document(
            page_content="Rails 7.1 introduces a new way to handle assets. "
            "The asset pipeline has been updated significantly. " * 20,
            metadata={"source": "https://guides.rubyonrails.org/7_1_release_notes.html",
                      "library": "rails", "doc_type": "release_notes", "version": "7.1"},
        ),
        Document(
            page_content="Upgrading from Rails 7.0 to 7.1 requires several steps. "
            "First, update your Gemfile. Then run bundle update rails. " * 20,
            metadata={"source": "https://guides.rubyonrails.org/upgrading_ruby_on_rails.html",
                      "library": "rails", "doc_type": "upgrade_guide", "version": "7.1"},
        ),
        Document(
            page_content="Ruby 3.2 brings significant performance improvements. "
            "YJIT is now enabled by default. Pattern matching is improved. " * 20,
            metadata={"source": "https://www.ruby-lang.org/en/news/2022/12/25/ruby-3-2-0-released/",
                      "library": "ruby", "doc_type": "release_notes", "version": "3.2"},
        ),
    ]


@pytest.fixture
def tmp_chroma_dir(tmp_path):
    """Temporary directory for Chroma DB."""
    return str(tmp_path / "chroma_db")


@pytest.fixture(autouse=True)
def set_test_env(monkeypatch):
    """Set environment variables for tests."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
