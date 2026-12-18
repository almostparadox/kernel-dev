import re

import pytest

from ladder import prompts


def test_agentic_profile_has_eight_turns():
    # system + 7 completed exchanges + final user turn = 16 messages
    convs = prompts.build_profile("B-8turn")
    assert len(convs[0]) == 16


def test_single_turn_profiles_are_one_exchange():
    assert len(prompts.build_profile("A-512-256")[0]) == 2
    assert len(prompts.build_profile("A-4096-128")[0]) == 2


def test_long_profile_is_longer_than_short():
    short = prompts.build_profile("A-512-256")[0][1]["content"]
    long_ = prompts.build_profile("A-4096-128")[0][1]["content"]
    assert len(long_) > 4 * len(short)


def test_hash_is_stable_and_profile_specific():
    a1 = prompts.prompt_set_hash(prompts.build_profile("A-512-256"))
    a2 = prompts.prompt_set_hash(prompts.build_profile("A-512-256"))
    b = prompts.prompt_set_hash(prompts.build_profile("B-8turn"))
    assert a1 == a2
    assert a1 != b
    assert re.fullmatch(r"[0-9a-f]{64}", a1)


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        prompts.build_profile("C-nope")
