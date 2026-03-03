"""CLI: gemlift ingest / ask / eval."""

from __future__ import annotations

import logging
import sys

import click

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@click.group()
def main() -> None:
    """Gemlift — RAG agent for Ruby/Rails/gem library upgrade guidance."""


@main.command()
@click.option(
    "--source",
    default="rails",
    show_default=True,
    type=click.Choice(["rails", "ruby", "bundler", "all"]),
    help="Library sources to ingest.",
)
@click.option(
    "--splitter",
    default="recursive",
    show_default=True,
    type=click.Choice(["recursive", "semantic"]),
    help="Text splitting strategy.",
)
def ingest(source: str, splitter: str) -> None:
    """Crawl documentation sources and index into Chroma."""
    from gemlift.ingestion.pipeline import run_ingestion

    click.echo(f"Ingesting {source!r} docs with {splitter!r} splitter...")
    state = run_ingestion(library=source, splitter_strategy=splitter)
    click.echo(f"Indexed {state['indexed_count']} chunks into Chroma.")


@main.command()
@click.argument("question")
@click.option("--library", default="", help="Filter by library (rails/ruby/bundler).")
@click.option("--from-version", default="", help="Source version.")
@click.option("--to-version", default="", help="Target version.")
def ask(question: str, library: str, from_version: str, to_version: str) -> None:
    """Ask an upgrade question and get an answer from the RAG agent."""
    from gemlift import config
    from gemlift.agent.graph import build_query_graph
    from gemlift.agent.state import AgentState
    from gemlift.indexing.vector_store import get_vector_store
    from langchain_anthropic import ChatAnthropic

    if not config.ANTHROPIC_API_KEY:
        click.echo("Error: ANTHROPIC_API_KEY is not set.", err=True)
        sys.exit(1)

    llm = ChatAnthropic(
        model=config.CLAUDE_MODEL,
        api_key=config.ANTHROPIC_API_KEY,
    )
    store = get_vector_store(backend="chroma")
    graph = build_query_graph(store, llm)

    state: AgentState = {
        "query": question,
        "library": library,
        "from_version": from_version,
        "to_version": to_version,
        "retrieved_docs": [],
        "answer": "",
    }

    click.echo(f"Querying: {question!r}")
    result = graph.invoke(state)
    click.echo("\n" + "=" * 60)
    click.echo(result["answer"])
    click.echo("=" * 60)

    if result["retrieved_docs"]:
        click.echo(f"\nSources ({len(result['retrieved_docs'])} docs):")
        for doc in result["retrieved_docs"]:
            src = doc.metadata.get("source", "unknown")
            click.echo(f"  - {src}")


@main.command()
@click.option(
    "--dataset",
    default=None,
    help="Path to eval QA dataset JSON (uses builtin if not provided).",
)
@click.option(
    "--output",
    default=None,
    help="Directory to write results JSON.",
)
def eval(dataset: str | None, output: str | None) -> None:
    """Run RAG pipeline evaluation and print ragas metrics."""
    from gemlift import config
    from gemlift.evaluation.dataset import load_eval_dataset
    from gemlift.evaluation.pipeline_eval import run_evaluation
    from gemlift.indexing.vector_store import get_vector_store
    from gemlift.retrieval.retriever import build_retriever
    from langchain_anthropic import ChatAnthropic

    if not config.ANTHROPIC_API_KEY:
        click.echo("Error: ANTHROPIC_API_KEY is not set.", err=True)
        sys.exit(1)

    eval_data = load_eval_dataset(dataset)
    click.echo(f"Loaded {len(eval_data)} evaluation examples.")

    llm = ChatAnthropic(
        model=config.CLAUDE_MODEL,
        api_key=config.ANTHROPIC_API_KEY,
    )
    store = get_vector_store(backend="chroma")
    retriever = build_retriever(store)

    out_dir = output or config.EVAL_RESULTS_DIR
    results = run_evaluation(eval_data, retriever, llm, output_dir=out_dir)

    click.echo("\n" + "=" * 60)
    click.echo("RAG Evaluation Results")
    click.echo("=" * 60)
    for metric, score in results["scores"].items():
        click.echo(f"  {metric:<30} {score:.4f}")
    click.echo(f"\nResults written to: {out_dir}")
