"""LangGraph upgrade agent graph."""
from langgraph.graph import StateGraph, END
from .state import UpgradeState
from .nodes import make_retrieve_node, make_generate_node


def build_upgrade_agent(retriever, llm):
    """Build and compile the upgrade agent graph."""
    graph = StateGraph(UpgradeState)

    graph.add_node("retrieve", make_retrieve_node(retriever))
    graph.add_node("generate", make_generate_node(llm))

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def run_upgrade(agent, library: str, from_version: str, to_version: str, task: str) -> dict:
    """Run the upgrade agent and return the state."""
    initial_state: UpgradeState = {
        "library": library,
        "from_version": from_version,
        "to_version": to_version,
        "task": task,
        "retrieved_chunks": [],
        "context": "",
        "response": "",
        "error": None,
    }
    return agent.invoke(initial_state)
