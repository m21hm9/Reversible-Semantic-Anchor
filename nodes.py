from __future__ import annotations

from typing import Annotated, Any, TypedDict

import numpy as np
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class RSAState(TypedDict):
    """Shared LangGraph state for the reversible semantic anchor workflow."""

    messages: Annotated[list[AnyMessage], add_messages]
    semantic_anchor: np.ndarray | None
    drift_history: list[float]


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Small local cosine helper for drift tracking."""
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def rsa_encoder(user_request: str) -> np.ndarray:
    """Mock RSA encoder: deterministically maps request -> semantic anchor."""
    # Deterministic mock behavior without external model dependencies.
    seed = abs(hash(user_request)) % (2**32)
    rng = np.random.default_rng(seed)
    return rng.normal(size=384).astype(np.float32)


def rsa_decoder(anchor: np.ndarray) -> str:
    """Mock RSA decoder: reconstructs a compact intent description."""
    norm = float(np.linalg.norm(anchor))
    focus = float(np.mean(np.abs(anchor)))
    return (
        "Reconstructed intent: stable semantic request representation "
        f"(anchor_norm={norm:.4f}, focus={focus:.4f})."
    )


def encoder_node(state: RSAState) -> dict[str, Any]:
    """Agent A (Encoder): update semantic anchor from the latest user request."""
    messages = state.get("messages", [])

    user_request = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            user_request = msg.content if isinstance(msg.content, str) else str(msg.content)
            break

    if not user_request:
        user_request = "No user request provided."

    new_anchor = rsa_encoder(user_request)
    previous_anchor = state.get("semantic_anchor")

    drift_history = list(state.get("drift_history", []))
    if previous_anchor is not None:
        sim = _cosine_similarity(previous_anchor, new_anchor)
        # Lower similarity implies larger semantic drift.
        drift_history.append(sim)
    else:
        drift_history.append(1.0)

    return {
        "semantic_anchor": new_anchor,
        "drift_history": drift_history,
        "messages": [AIMessage(content="Encoder updated semantic anchor.")],
    }


def decoder_node(state: RSAState) -> dict[str, Any]:
    """Agent B (Decoder): reconstruct intent from anchor and produce response."""
    anchor = state.get("semantic_anchor")
    if anchor is None:
        reconstructed = "Reconstructed intent unavailable (missing semantic anchor)."
    else:
        reconstructed = rsa_decoder(anchor)

    drift_history = state.get("drift_history", [])
    latest_similarity = drift_history[-1] if drift_history else None

    response = (
        f"{reconstructed} Final response: I have interpreted your intent and "
        "generated this answer from the reversible semantic anchor."
    )
    if latest_similarity is not None:
        response += f" Current semantic stability score={latest_similarity:.4f}."

    return {"messages": [AIMessage(content=response)]}


def build_graph():
    """Build the two-agent LangGraph workflow."""
    graph = StateGraph(RSAState)
    graph.add_node("encoder", encoder_node)
    graph.add_node("decoder", decoder_node)
    graph.add_edge(START, "encoder")
    graph.add_edge("encoder", "decoder")
    graph.add_edge("decoder", END)
    return graph.compile()

