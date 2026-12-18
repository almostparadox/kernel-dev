import pytest

from ladder import rungs


def test_all_rungs_defined():
    assert rungs.RUNG_IDS == ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8")


def test_cumulative_kwargs():
    r4 = rungs.engine_kwargs("R4", "m")
    assert rungs.engine_kwargs("R3", "m")["enforce_eager"] is False
    assert r4["enforce_eager"] is False
    assert r4["speculative_config"] is not None


def test_r0_has_no_engine():
    assert rungs.engine_kwargs("R0", "m") == {"engine": "hf"}


def test_bit_identical_rungs():
    assert rungs.requires_bit_identical("R3") is True
    assert rungs.requires_bit_identical("R7") is True
    assert rungs.requires_bit_identical("R5") is False


def test_unknown_rung_raises():
    with pytest.raises(KeyError):
        rungs.engine_kwargs("R99", "m")


def test_prefix_caching_is_off_until_r7():
    """vLLM 0.34 turns prefix caching on by default; the baseline must pin it off.

    Without the pin R2..R6 already have it, so R7 would measure nothing and the
    repeated-prompt batches could hit a cached prefix.
    """
    for rung in ("R2", "R3", "R4", "R5", "R6"):
        assert rungs.engine_kwargs(rung, "m")["enable_prefix_caching"] is False
    assert rungs.engine_kwargs("R7", "m")["enable_prefix_caching"] is True


def test_r4_speculative_config_is_valid_ngram():
    """vLLM 0.34 rejects speculative_config without num_speculative_tokens."""
    spec = rungs.engine_kwargs("R4", "m")["speculative_config"]
    assert spec["method"] == "ngram"
    assert spec["num_speculative_tokens"] >= 1


def test_r8_changes_only_the_scheduler_budget():
    """Chunked prefill is default-on in 0.34; R8's single delta is max_num_batched_tokens."""
    r7 = rungs.engine_kwargs("R7", "m")
    r8 = rungs.engine_kwargs("R8", "m")
    changed = {k for k in set(r7) | set(r8) if r7.get(k) != r8.get(k)}
    assert changed == {"max_num_batched_tokens"}
