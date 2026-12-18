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


def test_render_conversation_includes_every_turn_and_role():
    conv = prompts.build_profile("B-8turn")[0]
    text = prompts.render_conversation(conv)
    assert text.startswith("SYSTEM:\n")
    assert "Turn 1." in text and "Turn 8." in text
    assert "ASSISTANT:\nTurn 1 finding" in text
    assert text.endswith("ASSISTANT:\n")


def test_render_single_turn_keeps_the_system_turn():
    conv = prompts.build_profile("A-512-256")[0]
    text = prompts.render_conversation(conv)
    assert text.startswith("SYSTEM:\n")
    assert "USER:\n" in text
    assert text.endswith("ASSISTANT:\n")


def test_output_budget_matches_the_profile_name():
    assert prompts.output_budget("A-512-256") == 256
    assert prompts.output_budget("A-4096-128") == 128
    assert prompts.output_budget("B-8turn") == 512
    with pytest.raises(KeyError):
        prompts.output_budget("C-nope")


def test_nominal_isl_matches_the_profile_name():
    """The profile names promise ISL 512 and 4096; measure them with the real tokenizer.

    The first cut built 695 and 4,791 tokens — a reader who counts would find the
    name lying by 36%.
    """
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    short = prompts.render_conversation(prompts.build_profile("A-512-256")[0])
    long_ = prompts.render_conversation(prompts.build_profile("A-4096-128")[0])
    n_short = len(tok(short)["input_ids"])
    n_long = len(tok(long_)["input_ids"])
    assert abs(n_short - 512) <= 4, f"A-512-256 is {n_short} tokens"
    assert abs(n_long - 4096) <= 8, f"A-4096-128 is {n_long} tokens"
