"""Click CLI for gemlift."""
import asyncio
import logging
import sys
from pathlib import Path

import click

from .config import settings


def _setup_logging(level: str):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )


def _build_components():
    """Build all components from config."""
    from .ingestion import WebCrawler, DocumentChunker, IngestionPipeline
    from .indexing import SentenceTransformerEmbedder, ChromaVectorStore
    from .memory import ErrorStore
    from .retrieval import HybridRetriever
    from .agent import build_upgrade_agent

    embedder = SentenceTransformerEmbedder(
        model_path=settings.embedding_model_path,
        model_name=settings.embedding_model_name,
    )

    # Use chromadb's built-in sentence-transformer embedding function
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    emb_fn = SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model_name
    )

    kb_store = ChromaVectorStore(
        chroma_path=settings.chroma_path,
        collection_name=settings.knowledge_collection,
        embedding_fn=emb_fn,
    )
    error_vs = ChromaVectorStore(
        chroma_path=settings.chroma_path,
        collection_name=settings.error_collection,
        embedding_fn=emb_fn,
    )
    error_store = ErrorStore(vector_store=error_vs)

    crawler = WebCrawler()
    chunker = DocumentChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    pipeline = IngestionPipeline(crawler=crawler, chunker=chunker, vector_store=kb_store)
    retriever = HybridRetriever(
        kb_store=kb_store,
        error_store=error_store,
        verified_fix_boost=settings.verified_fix_boost,
    )
    return pipeline, retriever, error_store


@click.group()
@click.option("--log-level", default=settings.log_level, help="Logging level")
def cli(log_level: str):
    """Gemlift — RAG-based library upgrade assistant."""
    _setup_logging(log_level)


@cli.command()
@click.option("--library", "-l", multiple=True, help="Library to ingest (default: all)")
@click.option("--url", "-u", multiple=True, help="Custom URL to ingest")
def ingest(library, url):
    """Crawl and ingest upgrade documentation."""
    pipeline, _, _ = _build_components()

    async def run():
        if url:
            stats = await pipeline.ingest_urls(list(url))
        else:
            libs = list(library) if library else None
            all_stats = {"docs": 0, "chunks": 0}
            libs_to_process = libs or ["rails", "ruby", "bundler"]
            for lib in libs_to_process:
                stats = await pipeline.ingest_library(lib)
                all_stats["docs"] += stats["docs"]
                all_stats["chunks"] += stats["chunks"]
            stats = all_stats
        click.echo(f"Ingested {stats['docs']} documents, {stats['chunks']} chunks.")

    asyncio.run(run())


@cli.command()
@click.argument("question")
@click.option("--library", "-l", default=None)
@click.option("--from-version", "-f", default="", help="From version")
@click.option("--to-version", "-t", default="", help="To version")
def ask(question, library, from_version, to_version):
    """Ask the upgrade agent a question."""
    from langchain_anthropic import ChatAnthropic
    from .agent import build_upgrade_agent
    from .agent.graph import run_upgrade

    _, retriever, _ = _build_components()

    llm = ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
    )
    agent = build_upgrade_agent(retriever, llm)
    result = run_upgrade(
        agent,
        library=library or "rails",
        from_version=from_version or "unknown",
        to_version=to_version or "latest",
        task=question,
    )
    click.echo(result.get("response", "No response generated."))


@cli.command("report-error")
@click.option("--library", "-l", required=True)
@click.option("--from-version", "-f", required=True)
@click.option("--to-version", "-t", required=True)
@click.option("--error", "-e", required=True, help="Error message")
@click.option("--context", "-c", default="", help="Code context")
def report_error(library, from_version, to_version, error, context):
    """Report a failed upgrade attempt to the error memory."""
    _, _, error_store = _build_components()
    uid = error_store.store_error(
        library=library,
        from_version=from_version,
        to_version=to_version,
        error_message=error,
        context_code=context,
    )
    click.echo(f"Stored error. ID: {uid}")


@cli.command("confirm-fix")
@click.argument("error_id")
@click.argument("fix_text")
def confirm_fix(error_id, fix_text):
    """Mark an error as having a verified fix."""
    _, _, error_store = _build_components()
    error_store.confirm_fix(error_id, fix_text)
    click.echo(f"Fix confirmed for error {error_id}.")


@cli.command()
@click.option("--hour", default="02:00", help="Daily refresh time (HH:MM)")
def refresh(hour):
    """Start the scheduled knowledge refresh daemon."""
    from .scheduler import KnowledgeRefresher
    pipeline, _, _ = _build_components()
    refresher = KnowledgeRefresher(pipeline=pipeline)
    click.echo(f"Starting knowledge refresher (daily at {hour})...")
    refresher.run_scheduler()
