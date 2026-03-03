"""Build and load evaluation QA datasets for RAG evaluation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Fixed evaluation dataset for rail/ruby upgrade questions
BUILTIN_EVAL_DATASET: list[dict[str, Any]] = [
    {
        "question": "How do I upgrade Rails from 7.0 to 7.1?",
        "ground_truth": "To upgrade Rails from 7.0 to 7.1, update your Gemfile to specify gem 'rails', '~> 7.1.0', then run bundle update rails. Review the changelog for breaking changes and run your test suite.",
        "library": "rails",
        "from_version": "7.0",
        "to_version": "7.1",
    },
    {
        "question": "What are the new features in Rails 7.1?",
        "ground_truth": "Rails 7.1 introduces several new features including async query methods, composite primary keys, improved Dockerfile generation, and Bun support in the asset pipeline.",
        "library": "rails",
        "from_version": None,
        "to_version": "7.1",
    },
    {
        "question": "What breaking changes should I be aware of when upgrading to Rails 7.1?",
        "ground_truth": "Rails 7.1 has several breaking changes including changes to config.autoload_lib, changes to secret management, and deprecations in ActiveRecord. Check the upgrade guide for full details.",
        "library": "rails",
        "from_version": "7.0",
        "to_version": "7.1",
    },
    {
        "question": "How does Ruby 3.2 improve performance?",
        "ground_truth": "Ruby 3.2 improves performance mainly through YJIT (Yet Another JIT compiler) which is now enabled by default, providing significant speedups for real-world applications.",
        "library": "ruby",
        "from_version": None,
        "to_version": "3.2",
    },
    {
        "question": "What is the asset pipeline change in Rails 7.x?",
        "ground_truth": "Rails 7.x transitioned from Sprockets to Propshaft as the default asset pipeline, and introduced importmaps for JavaScript. The asset pipeline now supports Bun in Rails 7.1.",
        "library": "rails",
        "from_version": None,
        "to_version": "7.x",
    },
]


def load_eval_dataset(path: str | None = None) -> list[dict[str, Any]]:
    """Load evaluation dataset from JSON file, or return builtin dataset.

    Args:
        path: Path to JSON file. If None or file doesn't exist, returns builtin.

    Returns:
        List of QA dicts with keys: question, ground_truth, library.
    """
    if path is not None:
        p = Path(path)
        if p.exists():
            with p.open() as f:
                data = json.load(f)
            logger.info("Loaded %d eval examples from %s", len(data), path)
            return data

    logger.info("Using builtin eval dataset (%d examples)", len(BUILTIN_EVAL_DATASET))
    return BUILTIN_EVAL_DATASET


def save_eval_dataset(dataset: list[dict[str, Any]], path: str) -> None:
    """Save evaluation dataset to JSON file.

    Args:
        dataset: List of QA dicts.
        path: Output file path.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        json.dump(dataset, f, indent=2)
    logger.info("Saved %d eval examples to %s", len(dataset), path)
