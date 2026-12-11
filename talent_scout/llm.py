"""LLM access: Gemini primary, NVIDIA NIM fallback.

Decision D-003 (see DECISIONS.md): Gemini is primary because it's free and has
solid tool-calling and structured-output support; NVIDIA NIM is wired in as a
fallback via `.with_fallbacks()`, which doubles as the "fallback model when
the LLM returns malformed output" good-to-have.

Model names are read from the environment, not hard-coded, because free-tier
model names and limits change over time.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

# Loads .env once, on first import, so ADZUNA_*, GOOGLE_API_KEY and
# NVIDIA_API_KEY are available without the caller exporting them manually.
load_dotenv()

GEMINI_MODEL_ENV = "GEMINI_MODEL"
NIM_MODEL_ENV = "NIM_MODEL"
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
# nvidia/nemotron-3.5-lightning-30b-a3b: verified live, and listed in this
# client library's own bundled catalog as supporting both structured output
# and tool calling (unlike an earlier candidate, z-ai/glm-5.3-flash, which
# worked for chat/tools but failed structured output -- see DECISIONS.md
# D-014 and D-016 for the full investigation, including three other
# catalog-listed models that turned out to be retired).
DEFAULT_NIM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


@lru_cache(maxsize=1)
def get_primary_model() -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = os.environ.get(GEMINI_MODEL_ENV, DEFAULT_GEMINI_MODEL)
    return ChatGoogleGenerativeAI(model=model_name, temperature=0)


@lru_cache(maxsize=1)
def get_fallback_model() -> BaseChatModel | None:
    """None when NVIDIA_API_KEY isn't set -- the fallback is optional."""
    if not os.environ.get("NVIDIA_API_KEY"):
        return None
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    model_name = os.environ.get(NIM_MODEL_ENV, DEFAULT_NIM_MODEL)
    return ChatNVIDIA(model=model_name, temperature=0)


def get_model() -> BaseChatModel:
    """The model graph nodes should use: primary, with the fallback chained
    in via `.with_fallbacks()` when one is configured.

    The current fallback (nvidia/nemotron-3.5-lightning-30b-a3b) is verified
    to support plain chat, tool calling, and structured output, so
    `.with_fallbacks()` protects every node, including `fetch_agent`'s tool
    calling and the structured calls in `call_structured`. (An earlier
    candidate fallback model worked for chat/tools but not structured output
    -- see DECISIONS.md D-014/D-016. `structured.py` still adds its own
    same-model retry too, as cheap defense-in-depth: the NIM structured-output
    path can return `None` on malformed output instead of raising, which
    `.with_fallbacks()` wouldn't treat as a failure on its own.)
    """
    primary = get_primary_model()
    fallback = get_fallback_model()
    if fallback is None:
        return primary
    return primary.with_fallbacks([fallback])


def bind_tools(tools: list) -> BaseChatModel:
    """`get_model()` with tools bound -- its own function (rather than inlined
    at each call site) so tests can monkeypatch exactly this one seam to
    inject a fake tool-calling model, the same way `structured.py` does for
    structured-output calls."""
    return get_model().bind_tools(tools)


def clear_model_cache() -> None:
    """Used by tests so a changed environment (e.g. a monkeypatched API key)
    doesn't reuse a model instance built under different settings."""
    get_primary_model.cache_clear()
    get_fallback_model.cache_clear()
