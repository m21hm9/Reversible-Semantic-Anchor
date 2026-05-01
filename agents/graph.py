from __future__ import annotations

from agents.state import RSAState
from langgraph.graph import END, START, StateGraph
from nodes import decoder_node, encoder_node


def build_agent_graph():
    """Construct the RSA multi-agent graph: Agent_A -> Agent_B.

    Flow:
    1. Agent_A performs the initial task and writes `semantic_anchor` to state.
    2. Agent_B reads `semantic_anchor` from state and completes the work.
    """
    graph = StateGraph(RSAState)

    # Register nodes with the exact names requested.
    graph.add_node("Agent_A", encoder_node)
    graph.add_node("Agent_B", decoder_node)

    # Entry point and edges (explicit).
    graph.add_edge(START, "Agent_A")
    graph.add_edge("Agent_A", "Agent_B")
    graph.add_edge("Agent_B", END)

    return graph.compile()
