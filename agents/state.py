from __future__ import annotations

from typing import Annotated, TypedDict

import numpy as np
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class RSAState(TypedDict):
    """Shared LangGraph state for the reversible semantic anchor workflow."""

    messages: Annotated[list[AnyMessage], add_messages]
    semantic_anchor: np.ndarray | None
    drift_history: list[float]
