from __future__ import annotations

import torch
import torch.nn.functional as F
from agents.graph import build_agent_graph
from core.processor import RSALogic
from langchain_core.messages import AIMessage, HumanMessage
from models.decoder import RSADecoder
from models.encoder import RSAEncoder


SAMPLE_QUERY = "Translate the user's technical requirements into a project plan."


def _extract_final_output(messages: list[object]) -> str:
    """Return the last AI message content from graph state."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return "No AI output produced."


def _format_block(title: str, content: str) -> str:
    line = "=" * 72
    return f"{line}\n{title}\n{line}\n{content}\n"


def main() -> None:
    # 1) Instantiate RSA models (mocked/untrained usage for now).
    encoder = RSAEncoder(d_model=256)
    decoder = RSADecoder(latent_dim=256, output_dim=768)
    rsa_logic = RSALogic(encoder=encoder, decoder=decoder, latent_dim=256, token_dim=768)

    # 2) Initialize LangGraph workflow.
    graph = build_agent_graph()

    # 3) Build initial anchor from the input query (model side).
    initial_anchor = rsa_logic.create_anchor(SAMPLE_QUERY)  # (1, 256)

    # 4) Execute graph with the sample query.
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=SAMPLE_QUERY)],
            "semantic_anchor": None,
            "drift_history": [],
        }
    )
    final_messages = final_state.get("messages", [])
    final_output = _extract_final_output(final_messages)

    # 5) Compute semantic drift using anchor similarity:
    #    initial query anchor vs final output anchor.
    final_anchor = rsa_logic.create_anchor(final_output)
    drift_similarity = F.cosine_similarity(initial_anchor, final_anchor, dim=-1).mean().item()
    semantic_drift = 1.0 - drift_similarity

    # 6) Print clean formatted result.
    print(_format_block("RSA DEMO: INPUT QUERY", SAMPLE_QUERY))
    print(_format_block("LANGGRAPH FINAL OUTPUT", final_output))
    print(
        _format_block(
            "SEMANTIC DRIFT METRICS",
            f"Anchor Cosine Similarity : {drift_similarity:.4f}\n"
            f"Semantic Drift (1-sim)   : {semantic_drift:.4f}",
        )
    )


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
