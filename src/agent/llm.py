"""LLM factory: builds the chat model from LLM_PROVIDER / LLM_MODEL / LLM_API_KEY in .env.

To switch provider change only `.env` (and install the matching langchain package):

    ollama     -> pip install langchain-ollama       (local, e.g. qwen3:4b)
    openai     -> pip install langchain-openai
    anthropic  -> pip install langchain-anthropic
    google     -> pip install langchain-google-genai
"""
from __future__ import annotations

from typing import Any

from src import config

DEFAULT_MODELS = {
    "ollama": "qwen3:4b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "google": "gemini-2.0-flash",
    "groq": "qwen/qwen3.8-27b",
}

SUPPORTED_PROVIDERS = tuple(DEFAULT_MODELS)


class LLMConfigError(RuntimeError):
    """Raised when the LLM settings in .env are unusable (clear message for the user)."""


def _need_key(provider: str) -> str:
    if not config.LLM_API_KEY:
        raise LLMConfigError(
            f"LLM_PROVIDER={provider} needs LLM_API_KEY in your .env file."
        )
    return config.LLM_API_KEY


def _import_error(provider: str, package: str, exc: Exception) -> LLMConfigError:
    return LLMConfigError(
        f"Provider '{provider}' needs the package '{package}'. "
        f"Install it with: pip install {package}  ({exc})"
    )


def build_chat_model() -> Any:
    """Create the plain chat model (no tools bound)."""
    provider = config.LLM_PROVIDER
    if provider not in DEFAULT_MODELS:
        raise LLMConfigError(
            f"Unknown LLM_PROVIDER '{provider}'. Use one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    model = config.LLM_MODEL or DEFAULT_MODELS[provider]
    temperature = config.LLM_TEMPERATURE

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise _import_error(provider, "langchain-ollama", exc) from exc
        return ChatOllama(
            model=model,
            temperature=temperature,
            base_url=config.OLLAMA_BASE_URL,
            client_kwargs={"timeout": config.LLM_TIMEOUT_S},
        )

    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise _import_error(provider, "langchain-openai", exc) from exc
        return ChatOpenAI(
            model=model,
            api_key=_need_key(provider),
            temperature=temperature,
            timeout=config.LLM_TIMEOUT_S,
        )

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise _import_error(provider, "langchain-anthropic", exc) from exc
        return ChatAnthropic(
            model=model,
            api_key=_need_key(provider),
            temperature=temperature,
            timeout=config.LLM_TIMEOUT_S,
        )

    if provider == "groq":
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise _import_error(provider, "langchain-groq", exc) from exc
        return ChatGroq(
            model_name=model,
            groq_api_key=_need_key(provider),
            temperature=temperature,
            timeout=config.LLM_TIMEOUT_S,
        )

    # google
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise _import_error(provider, "langchain-google-genai", exc) from exc
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=_need_key(provider),
        temperature=temperature,
    )


def get_llm(bind_tools: bool = True) -> Any:
    """Return the chat model, optionally with the three agent tools bound."""
    llm = build_chat_model()
    if not bind_tools:
        return llm
    from src.tools import get_tools  # imported here to avoid a circular import

    return llm.bind_tools(get_tools())


def uses_qwen3() -> bool:
    model = (config.LLM_MODEL or DEFAULT_MODELS.get(config.LLM_PROVIDER, "")).lower()
    return config.LLM_PROVIDER == "ollama" and model.startswith("qwen3")
