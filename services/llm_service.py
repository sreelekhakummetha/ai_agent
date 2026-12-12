"""Configurable LLM service supporting Google Gemini and Groq with tool calling."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Type, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from config import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMConfigurationError(Exception):
    """Raised when the configured LLM provider lacks valid credentials."""


class LLMExecutionError(Exception):
    """Raised when an LLM call fails at runtime."""


def is_llm_configured(provider: Optional[str] = None) -> bool:
    """Return True if the selected LLM provider has a non-placeholder API key."""
    settings = get_settings()
    selected = (provider or settings.llm_provider).strip().lower()
    if selected == "groq":
        key = settings.groq_api_key
        return bool(key and "your_groq" not in key.lower())
    key = settings.google_api_key
    return bool(key and "your_google" not in key.lower())


def get_chat_model(
    provider: Optional[str] = None,
    temperature: float = 0.1,
) -> BaseChatModel:
    """Instantiate the configured LangChain chat model (Google Gemini or Groq)."""
    settings = get_settings()
    selected = (provider or settings.llm_provider).strip().lower()

    if selected == "groq":
        if not is_llm_configured("groq"):
            raise LLMConfigurationError("GROQ_API_KEY is missing or set to a placeholder in .env.")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=temperature,
            timeout=settings.api_timeout_seconds * 2,
            max_retries=2,
        )

    if selected == "gemini":
        if not is_llm_configured("gemini"):
            raise LLMConfigurationError("GOOGLE_API_KEY is missing or set to a placeholder in .env.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs: Dict[str, Any] = {
            "model": settings.gemini_model,
            "google_api_key": settings.google_api_key,
            "max_retries": 2,
            "max_output_tokens": 8192,
        }
        if settings.gemini_model.startswith("gemini-2.5"):
            kwargs["thinking_budget"] = 512
        else:
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)

    raise LLMConfigurationError(f"Unsupported LLM_PROVIDER '{selected}'. Choose 'gemini' or 'groq'.")


def invoke_structured_output(
    schema: Type[T],
    system_prompt: str,
    user_prompt: str,
    model: Optional[BaseChatModel] = None,
    provider: Optional[str] = None,
    temperature: float = 0.1,
) -> T:
    """Invoke the chat model with Pydantic structured output validation."""
    chat_model = model or get_chat_model(provider=provider, temperature=temperature)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    try:
        # Prefer native JSON schema constrained decoding on Gemini to prevent invalid JSON
        if chat_model.__class__.__name__ == "ChatGoogleGenerativeAI":
            structured_llm = chat_model.with_structured_output(schema, method="json_schema")
        else:
            structured_llm = chat_model.with_structured_output(schema)
        result = structured_llm.invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
        raise LLMExecutionError(f"Structured output returned unexpected type: {type(result).__name__}")
    except LLMConfigurationError:
        raise
    except Exception as exc:
        raise LLMExecutionError(f"LLM structured output failure: {exc}") from exc


def run_tool_calling_cycle(
    system_prompt: str,
    user_prompt: str,
    tools: Sequence[BaseTool],
    model: Optional[BaseChatModel] = None,
    provider: Optional[str] = None,
    max_turns: int = 6,
) -> Dict[str, Any]:
    """Execute a genuine LangChain bind_tools + ToolNode conversation cycle.

    The LLM decides which tool calls to invoke; LangGraph's ToolNode executes
    those tool calls and returns ToolMessages back to the LLM until completion.
    """
    chat_model = model or get_chat_model(provider=provider, temperature=0.0)
    bound_model = chat_model.bind_tools(list(tools))
    tool_node = ToolNode(list(tools))

    messages: List[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    tool_messages: List[ToolMessage] = []
    tool_calls_log: List[Dict[str, Any]] = []

    for turn in range(max_turns):
        try:
            ai_msg = bound_model.invoke(messages)
        except Exception as exc:
            raise LLMExecutionError(f"Tool-calling model invocation failed on turn {turn + 1}: {exc}") from exc

        if not isinstance(ai_msg, AIMessage):
            ai_msg = AIMessage(content=str(ai_msg))
        messages.append(ai_msg)

        calls = getattr(ai_msg, "tool_calls", None) or []
        if not calls:
            break

        for tc in calls:
            tool_calls_log.append({"name": tc.get("name"), "args": tc.get("args", {})})

        try:
            tool_result = tool_node.invoke({"messages": messages})
            new_msgs = tool_result.get("messages", [])
        except Exception as exc:
            raise LLMExecutionError(f"ToolNode execution failed on turn {turn + 1}: {exc}") from exc

        for msg in new_msgs:
            if isinstance(msg, ToolMessage):
                tool_messages.append(msg)
        messages.extend(new_msgs)

    return {
        "messages": messages,
        "tool_messages": tool_messages,
        "tool_calls_log": tool_calls_log,
    }
