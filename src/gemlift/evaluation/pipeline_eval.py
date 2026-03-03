"""End-to-end RAG pipeline evaluation using ragas."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def run_evaluation(
    eval_dataset: list[dict[str, Any]],
    retriever: Any,
    llm: Any,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Run RAG pipeline evaluation using ragas metrics.

    Evaluates:
    - context_precision: are retrieved chunks relevant to the question?
    - context_recall: are all relevant chunks retrieved?
    - answer_relevancy: does the answer address the question?
    - faithfulness: is the answer grounded in retrieved context?

    Args:
        eval_dataset: List of dicts with keys: question, ground_truth.
        retriever: LangChain retriever.
        llm: LangChain LLM (ChatAnthropic).
        output_dir: If provided, write results JSON to this directory.

    Returns:
        Dict with metric scores and per-question details.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )
    from langchain_anthropic import ChatAnthropic
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    from gemlift.indexing.embeddings import get_embedder

    # Build ragas dataset
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for item in eval_dataset:
        question = item["question"]
        questions.append(question)
        ground_truths.append(item.get("ground_truth", ""))

        # Retrieve context
        docs: list[Document] = retriever.invoke(question)
        context_texts = [d.page_content for d in docs]
        contexts.append(context_texts)

        # Generate answer
        if docs:
            context_str = "\n\n".join(context_texts)
            prompt = (
                f"Based on the following context, answer the question.\n\n"
                f"Context:\n{context_str}\n\n"
                f"Question: {question}\n\n"
                f"Answer:"
            )
        else:
            prompt = (
                f"Answer the following question. Note: no context was retrieved, "
                f"so answer based on general knowledge.\n\nQuestion: {question}\n\nAnswer:"
            )

        try:
            response = llm.invoke(prompt)
            answer = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.warning("LLM call failed for question %r: %s", question, e)
            answer = "Unable to generate answer."

        answers.append(answer)

    # Build ragas Dataset
    ragas_data = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    # Wrap embedder for ragas
    embedder = get_embedder()
    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embedder)

    metrics = [
        ContextPrecision(llm=ragas_llm),
        ContextRecall(llm=ragas_llm),
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
    ]

    logger.info("Running ragas evaluation on %d examples...", len(eval_dataset))
    result = evaluate(ragas_data, metrics=metrics)
    scores = result.to_pandas().mean().to_dict()

    output = {
        "timestamp": datetime.utcnow().isoformat(),
        "num_examples": len(eval_dataset),
        "scores": {k: float(v) for k, v in scores.items() if k != "__index_level_0__"},
        "per_question": [
            {
                "question": q,
                "answer": a,
                "num_context_docs": len(c),
                "ground_truth": gt,
            }
            for q, a, c, gt in zip(questions, answers, contexts, ground_truths)
        ],
    }

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_file = out_path / f"eval_{ts}.json"
        with out_file.open("w") as f:
            json.dump(output, f, indent=2)
        logger.info("Evaluation results written to %s", out_file)

    return output
