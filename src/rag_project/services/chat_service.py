"""Graph orchestration for streaming chat (guest and saved flows share this).

The graph runs without a checkpointer: history is supplied by the caller
(client transcript for guests, DB rows for signed-in users) and replayed
into the graph each turn. Tokens/status/citations are translated into the
SSE event protocol consumed by the frontend.
"""

import asyncio
import json
import logging
import uuid
from typing import AsyncIterator, Optional, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ..agent import NOT_ALLOWED_MSG, build_graph
from ..config import Settings

logger = logging.getLogger(__name__)

STAGE_BY_NODE = {
    "VALIDATION": "validating",
    "REWRITE_QUERY": "rewriting",
    "SHOULD_RETRIEVE": "searching",
    "RETRIEVER": "searching",
    "GENERATE_OUTPUT": "generating",
}


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def to_base_messages(history: Sequence[dict]) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for m in history or []:
        content = str(m.get("content", ""))
        if m.get("role") == "assistant":
            messages.append(AIMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))
    return messages


def _chunk_text(chunk) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content
        )
    return str(content or "")


class ChatService:
    def __init__(self, settings: Settings, graph=None) -> None:
        self.settings = settings
        self._graph = graph
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_generations)

    @property
    def graph(self):
        if self._graph is None:
            self._graph = build_graph()  # no checkpointer: callers replay history
        return self._graph

    async def stream_chat(
        self, history: Sequence[dict], latest_user_text: str
    ) -> AsyncIterator[tuple[str, dict]]:
        """Yield (event, data) pairs: status / citations / token / done / error."""
        async with self._semaphore:
            async for event, data in self._stream_locked(history, latest_user_text):
                yield event, data

    async def _stream_locked(
        self, history: Sequence[dict], latest_user_text: str
    ) -> AsyncIterator[tuple[str, dict]]:
        messages = to_base_messages(history)
        messages.append(HumanMessage(content=latest_user_text))
        inputs = {
            "messages": messages,
            "users_query": latest_user_text,
            "standalone_query": latest_user_text,
            "context": [],
            "citations": [],
        }
        config = {"configurable": {"thread_id": uuid.uuid4().hex}}

        seen_stages: set[str] = set()
        node_outputs: dict[str, dict] = {}
        accumulated = ""
        citations: list = []
        final_response = ""
        valid_query = True
        standalone_query = latest_user_text

        try:
            async for event in self.graph.astream_events(inputs, config, version="v2"):
                etype = event.get("event")
                metadata = event.get("metadata") or {}
                node = metadata.get("langgraph_node")
                data = event.get("data") or {}

                if etype == "on_chain_start" and node in STAGE_BY_NODE:
                    stage = STAGE_BY_NODE[node]
                    if stage not in seen_stages:
                        seen_stages.add(stage)
                        yield "status", {"stage": stage}

                elif etype == "on_chat_model_stream" and node == "GENERATE_OUTPUT":
                    delta = _chunk_text(data.get("chunk"))
                    if delta:
                        accumulated += delta
                        yield "token", {"delta": delta}

                elif etype == "on_chain_end" and node:
                    output = data.get("output")
                    if isinstance(output, dict):
                        node_outputs[node] = output
                    if node == "VALIDATION" and isinstance(output, dict):
                        valid_query = bool(output.get("valid_query", True))
                    elif node == "REWRITE_QUERY" and isinstance(output, dict):
                        standalone_query = output.get("standalone_query", standalone_query)
                    elif node == "RETRIEVER" and isinstance(output, dict):
                        citations = output.get("citations") or []
                        yield "citations", {"citations": citations}
                    elif node == "GENERATE_OUTPUT" and isinstance(output, dict):
                        final_response = output.get("response", "") or final_response
                        citations = output.get("citations") or citations
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("chat stream failed")
            yield "error", {
                "code": "generation_error",
                "message": "The assistant could not generate a response. Please try again.",
            }
            return

        if not valid_query:
            validation_out = node_outputs.get("VALIDATION") or {}
            final_response = validation_out.get("response") or NOT_ALLOWED_MSG
        elif not final_response:
            final_response = accumulated.strip()

        if not final_response:
            yield "error", {
                "code": "empty_response",
                "message": "The assistant returned an empty response. Please try again.",
            }
            return

        if not accumulated:
            yield "token", {"delta": final_response}

        yield "done", {
            "response": final_response,
            "citations": citations,
            "standalone_query": standalone_query,
            "valid_query": valid_query,
        }
