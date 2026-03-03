"""Manual retrieval metrics: precision@k, recall@k, MRR."""

from __future__ import annotations


def precision_at_k(
    retrieved: list[str], relevant: set[str], k: int
) -> float:
    """Fraction of top-k retrieved docs that are relevant.

    Args:
        retrieved: Ordered list of retrieved document IDs.
        relevant: Set of relevant document IDs.
        k: Cutoff rank.

    Returns:
        Precision@k in [0, 1].
    """
    if k == 0:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k


def recall_at_k(
    retrieved: list[str], relevant: set[str], k: int
) -> float:
    """Fraction of relevant docs found in top-k retrieved.

    Args:
        retrieved: Ordered list of retrieved document IDs.
        relevant: Set of relevant document IDs.
        k: Cutoff rank.

    Returns:
        Recall@k in [0, 1].
    """
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def mean_reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """Reciprocal rank of the first relevant result.

    Args:
        retrieved: Ordered list of retrieved document IDs.
        relevant: Set of relevant document IDs.

    Returns:
        MRR in [0, 1].
    """
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0
