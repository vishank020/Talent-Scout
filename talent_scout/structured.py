"""One small function graph nodes call to get a validated Pydantic object back
from the LLM, instead of touching `model.with_structured_output(...)` directly
everywhere.

Two reasons this exists as its own module:
1. It is the single seam tests patch to inject canned, deterministic responses
   -- so routing, the pause/resume cycle and the fetch-loop cap can all be
   tested without any API key or network call.
2. It keeps every node's prompt-building separate from the mechanics of
   calling the model, which is what makes each node explainable on its own.
"""

from __future__ import annotations

import logging
from typing import TypeVar

from pydantic import BaseModel

from talent_scout.llm import get_model

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)

# Cross-model fallback (llm.py's get_model()) already covers most failures.
# This same-model retry is a cheap second layer: it also catches the case
# where a provider's structured-output path returns None on malformed output
# instead of raising (see llm.py's get_model() docstring), which the
# fallback mechanism wouldn't treat as a failure on its own.
MAX_STRUCTURED_ATTEMPTS = 2


def call_structured(prompt: str, schema: type[T]) -> T:
    """Call the LLM and force its answer into `schema`, retrying once on
    failure before giving up. Raises if every attempt fails -- callers decide
    whether that's recoverable."""
    model = get_model()
    structured_model = model.with_structured_output(schema)

    last_error: Exception | None = None
    for attempt in range(1, MAX_STRUCTURED_ATTEMPTS + 1):
        try:
            result = structured_model.invoke(prompt)
            if not isinstance(result, schema):
                # Some providers return a dict instead of the Pydantic instance.
                result = schema.model_validate(result)
            return result
        except Exception as exc:  # noqa: BLE001 -- deliberately broad: any
            # malformed-output or validation failure should trigger a retry.
            last_error = exc
            logger.warning(
                "call_structured attempt %d/%d for %s failed: %s",
                attempt,
                MAX_STRUCTURED_ATTEMPTS,
                schema.__name__,
                exc,
            )

    assert last_error is not None
    raise last_error
