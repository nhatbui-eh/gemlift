"""LangGraph nodes for the upgrade agent."""
import logging
from .state import UpgradeState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert software engineer specializing in library upgrades.
Given upgrade context and retrieved knowledge, provide:
1. Step-by-step upgrade instructions
2. Known breaking changes
3. Code changes needed (before/after)
4. Risks and warnings"""

UPGRADE_PROMPT = """## Upgrade Request
Library: {library}
From: {from_version}  →  To: {to_version}
Task: {task}

## Retrieved Knowledge (docs + past errors/fixes)
{context}

Provide a comprehensive upgrade guide."""


def build_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        tag = ""
        if c.get("source") == "error_memory":
            tag = "[VERIFIED FIX] " if c.get("metadata", {}).get("fix_worked") == "True" else "[PAST ERROR] "
        parts.append(f"{tag}{c['text']}\n---")
    return "\n\n".join(parts) if parts else "No relevant knowledge found."


def make_retrieve_node(retriever):
    def retrieve(state: UpgradeState) -> dict:
        query = f"{state['library']} upgrade {state['from_version']} to {state['to_version']} {state['task']}"
        chunks = retriever.retrieve(query, library=state["library"])
        context = build_context(chunks)
        logger.info("Retrieved %d chunks", len(chunks))
        return {"retrieved_chunks": chunks, "context": context}
    return retrieve


def make_generate_node(llm):
    def generate(state: UpgradeState) -> dict:
        from langchain_core.messages import HumanMessage, SystemMessage
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=UPGRADE_PROMPT.format(
                library=state["library"],
                from_version=state["from_version"],
                to_version=state["to_version"],
                task=state["task"],
                context=state["context"],
            )),
        ]
        try:
            result = llm.invoke(messages)
            response = result.content if hasattr(result, "content") else str(result)
            return {"response": response, "error": None}
        except Exception as exc:
            logger.error("LLM generation failed: %s", exc)
            return {"response": "", "error": str(exc)}
    return generate
