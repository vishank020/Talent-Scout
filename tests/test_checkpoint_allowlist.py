"""Regression test for DECISIONS.md D-015: `allowed_msgpack_modules` needs
exact (module, qualname) pairs, not a bare module-name prefix. Got this wrong
once; a real pause/resume run caught it (clarify received None instead of a
deserialized ClarityCheck and crashed with AttributeError) before this test
existed. This test would have caught it without needing a live run."""

from __future__ import annotations

import talent_scout.models as models_module
from talent_scout.graph import _own_model_allowlist


def test_allowlist_covers_every_class_actually_used_in_a_pause_resume_cycle():
    """These are the types that get checkpointed across the clarify
    interrupt in a real run (see the real-run finding this test locks in)."""
    allowlist = set(_own_model_allowlist())
    required = {"WorkMode", "HiringRequest", "ClarityCheck", "QuestionAnswer", "SearchPlan", "Posting"}
    covered = {name for _, name in allowlist}
    assert required <= covered


def test_allowlist_entries_are_exact_module_qualname_pairs():
    """A bare module prefix like ('talent_scout.models',) silently blocks
    everything -- JsonPlusSerializer needs the qualname too."""
    allowlist = _own_model_allowlist()
    assert allowlist, "allowlist should not be empty"
    for entry in allowlist:
        assert len(entry) == 2
        module, qualname = entry
        assert module == models_module.__name__
        assert hasattr(models_module, qualname)
