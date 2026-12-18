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
