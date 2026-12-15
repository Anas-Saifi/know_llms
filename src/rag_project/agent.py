"""LangGraph chat agent: validation -> rewrite -> retrieval -> generation.

Nodes are async and the LLM is built lazily, so importing this module is
cheap and does not require API keys. The generation node streams tokens
(plain-text output) while validation/rewrite stay structured; sources are
derived deterministically from retrieved citation metadata, not by the LLM.
"""

import asyncio
import json
import logging
from typing import List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage, trim_messages
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.checkpoint.memory import InMemorySaver

from .config import get_settings
from .retrieval import retrieval_pipeline_async

load_dotenv()

logger = logging.getLogger(__name__)

NOT_ALLOWED_MSG = "I do not have information to answer that."
MAX_HISTORY_MESSAGES = 8
MAX_RETRIES = 3


class ResponseSchema(BaseModel):
    response: str = Field(description="the response to the user's query")
    source: str = Field(description="the source of the response")


class ValidationSchema(BaseModel):
    valid_query: bool = Field(description="True if the query is related to LLMs otherwise False")
    response: Optional[str] = Field(
        default=None,
        description="Response telling how the user's query is invalid, only if it is invalid",
    )


class RewriteSchema(BaseModel):
    standalone_query: str = Field(
        description="the user's latest query rewritten so it is fully understandable without the conversation"
    )


class ShouldRetrieve(BaseModel):
    enough_context: bool = Field(
        description="true if the context is enough to answer the query otherwise false"
    )


class State(MessagesState):
    users_query: str
    standalone_query: str
    context: List[dict]
    citations: List[dict]
    response: str
    valid_query: bool
    source: str
    enough_context: bool


_llm: Optional[ChatOpenAI] = None


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        settings = get_settings()
        if not settings.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not configured; set it in the environment or .env"
            )
        _llm = ChatOpenAI(
            model=settings.chat_model,
            # Structured validation/rewrite and grounded generation must be
            # deterministic: at the provider-default temperature the free
            # models intermittently false-reject valid queries.
            temperature=0,
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
        )
    return _llm


def __getattr__(name):  # PEP 562: lazy backward-compatible `agent.llm`
    if name == "llm":
        return get_llm()
    raise AttributeError(name)


def structured(prompt, schema):
    """prompt -> LLM with structured output, retried (free models are flaky)."""
    return (prompt | get_llm().with_structured_output(schema)).with_retry(
        stop_after_attempt=MAX_RETRIES, wait_exponential_jitter=True
    )


def trimmed(messages):
    """Keep only the last few messages. Always starts on a human message."""
    return trim_messages(
        messages,
        max_tokens=MAX_HISTORY_MESSAGES,
        token_counter=len,
        strategy="last",
        start_on="human",
        include_system=False,
    )


def format_context(context) -> str:
    if not context:
        return "(none)"
    return json.dumps(context, indent=2, default=str)


def extract_citations(context) -> List[dict]:
    """Deterministic citation records from retrieval context items."""
    citations = []
    for item in context or []:
        if not isinstance(item, dict):
            continue
        citations.append(
            {
                "chunk_id": item.get("chunk_id"),
                "title": item.get("title", ""),
                "citation": item.get("citation", ""),
                "pages": item.get("pages", ""),
                "snippet": str(item.get("docs", ""))[:600],
            }
        )
    return citations


def source_from_citations(citations) -> str:
    seen = []
    for c in citations or []:
        label = c.get("citation") or c.get("title") or ""
        if label and label not in seen:
            seen.append(label)
    return "; ".join(seen[:3])


validation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant working for a rag application\n"
            "Your task is to validate the user's latest message (the last human message)\n"
            "IN SCOPE (valid_query=true): questions about LLMs or NLP, including how their "
            "components work — tokenization/BPE, transformers and attention, embeddings, "
            "decoding/inference (temperature, sampling), training and fine-tuning (LoRA, RLHF), "
            "evaluation/faithfulness, RAG, prompting, and NLP tasks (sentiment, translation, "
            "summarization). A how-it-works question about such a component is in scope even "
            "if it never repeats the words LLM/NLP.\n"
            "OUT OF SCOPE (valid_query=false): cooking, sports, weather, personal advice, "
            "creative writing, general science/history, pure math with no LLM/NLP connection, "
            "and non-ML programming (web, databases, DevOps).\n"
            "If the latest message mainly asks about LLMs/NLP but also contains a minor "
            "unrelated side request, it is still IN SCOPE (valid_query=true)\n"
            f"If the query is out of scope, store exactly '{NOT_ALLOWED_MSG}' in the response field\n"
            "The latest message can be a continuation of a previous valid query, "
            "so read the entire conversation first before making the decision\n",
        ),
        MessagesPlaceholder("messages"),
    ]
)

# Second, independently-worded scope check used only to confirm a rejection:
# a query is refused only if BOTH checks reject it. This guards against
# single-sample false rejections from flaky free-tier models.
validation_confirm_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict scope classifier for an LLM/NLP rag application.\n"
            "Decide ONLY whether the user's latest message (the last human message) is about "
            "Large Language Models or Natural Language Processing, including how their "
            "components work: tokenizers, transformers/attention, embeddings, decoding, "
            "training/fine-tuning, evaluation, RAG, prompting, NLP tasks.\n"
            "How-it-works questions about these components are IN scope even when phrased "
            "generically. Read the whole conversation: a follow-up to an in-scope topic is "
            "IN scope. A message whose main request is LLM/NLP with a minor side request "
            "is IN scope.\n"
            "Pure math, cooking, sports, weather, personal topics, creative writing, or "
            "non-ML programming are OUT of scope.\n"
            f"If OUT of scope, store exactly '{NOT_ALLOWED_MSG}' in the response field\n",
        ),
        MessagesPlaceholder("messages"),
    ]
)

rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant working in a rag application\n"
            "Rewrite the user's latest message into a standalone query that can be understood "
            "without the conversation (resolve pronouns like 'it', 'that', 'the previous one')\n"
            "If it is already standalone, return it unchanged\n"
            "Do not answer the query\n",
        ),
        MessagesPlaceholder("messages"),
    ]
)

should_retrieve_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant working in a rag application\n"
            "Your task is to check if the retrieved context is enough to answer the user's latest query\n"
            "If it is, return true for enough_context, otherwise false\n"
            "Judge the context against the whole conversation\n\n"
            "context:\n{context}\n",
        ),
        MessagesPlaceholder("messages"),
        (
            "human",
            "Standalone version of my latest query: {query}\n"
            "Is the context above enough to answer it?",
        ),
    ]
)

llm_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant working in a rag application\n"
            "Your task is to generate a response to the user according to the context you are given\n"
            "The user will ask queries related to large language models (LLMs)\n"
            "Only generate the answer on the basis of the context\n"
            "If the context does not contain the answer, say you do not have information to answer that.\n"
            "Understand the context, then frame your response\n"
            "If the context contains relevant information about the topic even if incomplete, "
            "answer using it (noting limitations); only say you do not have information when "
            "the context is entirely unrelated to the query\n"
            "Use the earlier conversation to resolve follow-up questions\n",
        ),
        MessagesPlaceholder("history"),
        (
            "human",
            "query: {query}\n"
            "context: {context}",
        ),
    ]
)


async def validation_node(state):
    messages = trimmed(state["messages"])
    res = await structured(validation_prompt, ValidationSchema).ainvoke({"messages": messages})
    if not res.valid_query:
        # Confirm the rejection with an independently-worded check; only a
        # double rejection refuses the query (single false rejects happen).
        confirm = await structured(validation_confirm_prompt, ValidationSchema).ainvoke(
            {"messages": messages}
        )
        res = confirm if confirm.valid_query else res
    if res.valid_query:
        # Ignore any answer text the model stuffed into `response`.
        return {"valid_query": True, "response": "", "source": ""}
    return {
        "valid_query": False,
        "response": res.response or NOT_ALLOWED_MSG,
        "source": "",
    }


async def rewrite_query(state):
    if len(state["messages"]) <= 1:
        return {"standalone_query": state["users_query"]}
    chain = structured(rewrite_prompt, RewriteSchema)
    res = await chain.ainvoke({"messages": trimmed(state["messages"])})
    return {"standalone_query": res.standalone_query}


async def should_retrieve(state):
    context = state.get("context")
    if not context:
        return {"enough_context": False}
    chain = structured(should_retrieve_prompt, ShouldRetrieve)
    res = await chain.ainvoke(
        {
            "context": format_context(context),
            "messages": trimmed(state["messages"]),
            "query": state["standalone_query"],
        }
    )
    return {"enough_context": res.enough_context}


async def retrieve_context(state):
    context = await retrieval_pipeline_async(state["standalone_query"])
    return {"context": context, "citations": extract_citations(context)}


def _chunk_text(chunk) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for piece in content:
            if isinstance(piece, dict):
                parts.append(str(piece.get("text", "")))
            else:
                parts.append(str(piece))
        return "".join(parts)
    return str(content or "")


async def generate_output(state):
    """Stream a plain-text answer; LangGraph surfaces tokens as chat-model events."""
    chain = llm_prompt | get_llm()
    history = trimmed(state["messages"])[:-1]
    inputs = {
        "history": history,
        "query": state["users_query"],
        "context": format_context(state.get("context")),
    }
    parts: List[str] = []
    last_exc: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
        try:
            parts = []
            async for chunk in chain.astream(inputs):
                text = _chunk_text(chunk)
                if text:
                    parts.append(text)
            last_exc = None
            break
        except Exception as exc:  # retry only if nothing was streamed yet
            last_exc = exc
            if parts:
                logger.warning("generation stream interrupted, using partial text: %s", exc)
                break
            logger.warning("generation attempt %d/%d failed: %s", attempt + 1, MAX_RETRIES, exc)
    if last_exc is not None and not parts:
        raise RuntimeError(f"generation failed: {last_exc}") from last_exc
    text = "".join(parts).strip()
    if not text:
        raise RuntimeError("generation returned an empty response")
    citations = state.get("citations") or extract_citations(state.get("context"))
    return {
        "response": text,
        "source": source_from_citations(citations),
        "citations": citations,
        "messages": [AIMessage(content=text)],
    }


async def invalid_query_response(state):
    return {"messages": [AIMessage(content=state["response"])]}


def is_valid(state):
    return "REWRITE_QUERY" if state["valid_query"] else "INVALID_QUERY_RESPONSE"


def retrieved_or_not(state):
    return "GENERATE_OUTPUT" if state["enough_context"] else "RETRIEVER"


def build_graph(checkpointer=None):
    build = StateGraph(state_schema=State)
    build.add_node("VALIDATION", validation_node)
    build.add_node("REWRITE_QUERY", rewrite_query)
    build.add_node("SHOULD_RETRIEVE", should_retrieve)
    build.add_node("RETRIEVER", retrieve_context)
    build.add_node("GENERATE_OUTPUT", generate_output)
    build.add_node("INVALID_QUERY_RESPONSE", invalid_query_response)

    build.set_entry_point("VALIDATION")
    build.add_conditional_edges(
        "VALIDATION",
        is_valid,
        path_map={
            "REWRITE_QUERY": "REWRITE_QUERY",
            "INVALID_QUERY_RESPONSE": "INVALID_QUERY_RESPONSE",
        },
    )
    build.add_edge("REWRITE_QUERY", "SHOULD_RETRIEVE")
    build.add_conditional_edges(
        "SHOULD_RETRIEVE",
        retrieved_or_not,
        path_map={"GENERATE_OUTPUT": "GENERATE_OUTPUT", "RETRIEVER": "RETRIEVER"},
    )
    build.add_edge("RETRIEVER", "GENERATE_OUTPUT")
    build.add_edge("GENERATE_OUTPUT", END)
    build.add_edge("INVALID_QUERY_RESPONSE", END)

    if checkpointer is not None:
        return build.compile(checkpointer=checkpointer)
    return build.compile()


graph = build_graph(checkpointer=InMemorySaver())

# graph.get_graph().draw_mermaid_png(output_file_path="graph.png")


async def _amain() -> None:
    config = {"configurable": {"thread_id": "thread-1"}}
    while True:
        user_input = (await asyncio.to_thread(input, "You: ")).strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        try:
            res = await graph.ainvoke(
                {
                    "users_query": user_input,
                    "messages": [HumanMessage(content=user_input)],
                },
                config=config,
            )
            print(f"Agent: {res['response']} \n Source: {res.get('source', '')}")
        except Exception as e:
            print(f"Agent: something went wrong ({e}). Try again.")


def main() -> None:
    asyncio.run(_amain())


if __name__ == "__main__":
    main()
