"""Sweep driver tests: incremental results, stop conditions, integrity rungs.

A fake engine stands in for vLLM so the loop is exercised without a GPU. The
same loop runs unchanged on Kaggle, which is the point of keeping it in ladder/
rather than in a notebook cell.
"""

import json

import pytest

from ladder import sweep


class FakeGen:
    def __init__(self, token_ids, ttft_ms, per_token_ms):
        self.token_ids = list(token_ids)
        self.ttft_ms = ttft_ms
        self.per_token_ms = list(per_token_ms)


class FakeEngine:
    """Deterministic engine. `oom_at` call index raises CUDA OOM instead."""

    def __init__(self, ttft=100.0, tpot=20.0, ntok=4, tokens=None, oom_at=None):
        self.ttft, self.tpot, self.ntok = ttft, tpot, ntok
        self.tokens = tokens if tokens is not None else list(range(ntok))
        self.oom_at = oom_at
        self.calls = 0

    def generate(self, prompts, max_tokens):
        self.calls += 1
        if self.oom_at is not None and self.calls >= self.oom_at:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        ids = self.tokens[:max_tokens]
        return [
            FakeGen(ids, self.ttft, [self.tpot] * max(1, len(ids) - 1))
            for _ in prompts
        ]


class DriftingEngine(FakeEngine):
    """ttft is normal for the first config, then drifts — models a noisy cloud part."""

    def __init__(self, base=100.0, drift=130.0, switch_after=6):
        super().__init__(ttft=base)
        self.base, self.drift, self.switch_after = base, drift, switch_after

    def generate(self, prompts, max_tokens):
        self.ttft = self.base if self.calls < self.switch_after else self.drift
        return super().generate(prompts, max_tokens)


def test_percentile_interpolates_linearly():
    assert sweep.percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert sweep.percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)
    assert sweep.percentile([7.0], 99) == pytest.approx(7.0)


def test_run_config_reports_metrics_and_run_count():
    engine = FakeEngine()
    metrics = sweep.run_config(engine, ["p1", "p2"], max_tokens=8, concurrency=2)
    assert metrics["ttft_ms"]["p50"] == pytest.approx(100.0)
    assert metrics["tpot_ms"]["p50"] == pytest.approx(20.0)
    assert metrics["output_tokens_per_s"] > 0
    assert metrics["runs"] == 5


def test_sweep_writes_each_config_and_stops_on_oom(tmp_path):
    created = {"n": 0}

    def factory(rung):
        created["n"] += 1
        return FakeEngine(oom_at=None if created["n"] == 1 else 1)

    written = sweep.sweep(
        engine_factory=factory,
        out_root=tmp_path,
        rungs=("R2",),
        profiles=("A-512-256",),
        concurrencies=(1, 2),
    )
    files = sorted(tmp_path.glob("*.json"))
    assert len(files) == 2, files
    first = json.loads(files[0].read_text())
    second = json.loads(files[1].read_text())
    assert first["stopped_reason"] is None
    assert first["rung"] == "R2" and first["concurrency"] == 1
    assert second["stopped_reason"] == "oom"
    assert len(written) == 2


def test_oom_stops_remaining_concurrencies(tmp_path):
    created = {"n": 0}

    def factory(rung):
        created["n"] += 1
        return FakeEngine(oom_at=None if created["n"] == 1 else 1)

    sweep.sweep(
        engine_factory=factory,
        out_root=tmp_path,
        rungs=("R2",),
        profiles=("A-512-256",),
        concurrencies=(1, 2, 4, 8),
    )
    # c=1 measured, c=2 OOM -> remaining concurrencies are recorded as not_run
    names = sorted(p.name for p in tmp_path.glob("*.json"))
    assert any("c2" in n for n in names)
    assert any("c4" in n for n in names), "skipped concurrency must still be recorded"
    c4 = json.loads(next(p for p in tmp_path.glob("*c4*.json")).read_text())
    assert c4["stopped_reason"] == "not_run_after_oom"


def test_oom_stops_remaining_rungs(tmp_path):
    factory = lambda rung: FakeEngine(oom_at=1)  # noqa: E731 - first call OOMs
    sweep.sweep(
        engine_factory=factory,
        out_root=tmp_path,
        rungs=("R2", "R3"),
        profiles=("A-512-256",),
        concurrencies=(1,),
    )
    r3 = json.loads(next(p for p in tmp_path.glob("*R3*.json")).read_text())
    assert r3["stopped_reason"] == "not_run_after_oom"


def test_bit_identity_violation_names_the_prompt(tmp_path):
    reference = [1, 2, 3, 4]
    factory = lambda rung: FakeEngine(tokens=[9, 9, 9, 9])  # noqa: E731
    with pytest.raises(AssertionError, match="R3"):
        sweep.sweep(
            engine_factory=factory,
            out_root=tmp_path,
            rungs=("R3",),
            profiles=("A-512-256",),
            concurrencies=(1,),
            reference_tokens={"A-512-256": [reference]},
        )


def test_noise_band_flags_quarantine(tmp_path):
    factory = lambda rung: DriftingEngine()  # noqa: E731 - drifts after warmup+5
    written = sweep.sweep(
        engine_factory=factory,
        out_root=tmp_path,
        rungs=("R2",),
        profiles=("A-512-256",),
        concurrencies=(1,),
        noise_check=True,
    )
    assert written[0]["stopped_reason"] == "quarantined_noisy_runner"


class ClosingEngine(FakeEngine):
    """FakeEngine that records teardown, so the loop can be held to it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.closed = 0

    def close(self):
        self.closed += 1


def test_sweep_closes_every_engine_it_creates(tmp_path):
    """vLLM holds VRAM until told; four leaked engines OOM'd R3 on a 16 GB T4."""
    made = []

    def factory(rung):
        engine = ClosingEngine()
        made.append(engine)
        return engine

    sweep.sweep(
        engine_factory=factory,
        out_root=tmp_path,
        rungs=("R2",),
        profiles=("A-512-256",),
        concurrencies=(1, 4),
    )
    assert len(made) == 2, "one engine per configuration, as configured"
    assert [engine.closed for engine in made] == [1, 1], "each engine torn down exactly once"


def test_engine_is_closed_after_an_oom(tmp_path):
    made = []

    def factory(rung):
        engine = ClosingEngine(oom_at=1)
        made.append(engine)
        return engine

    sweep.sweep(
        engine_factory=factory,
        out_root=tmp_path,
        rungs=("R2",),
        profiles=("A-512-256",),
        concurrencies=(1,),
    )
    assert made[0].closed == 1, "a failed configuration must not leak its engine"


def test_engine_is_closed_when_bit_identity_breaks(tmp_path):
    made = []
    expected = {"A-512-256": [[9, 9, 9]]}

    def factory(rung):
        engine = ClosingEngine(tokens=[1, 2, 3])
        made.append(engine)
        return engine

    with pytest.raises(AssertionError):
        sweep.sweep(
            engine_factory=factory,
            out_root=tmp_path,
            rungs=("R3",),
            profiles=("A-512-256",),
            concurrencies=(1,),
            reference_tokens=expected,
        )
    assert made[0].closed == 1, "an integrity failure must not leak its engine"


def test_integrity_rung_compares_against_tokens_captured_in_the_same_run(tmp_path):
    """R3 must be held to R2's exact tokens even when no reference is passed in.

    Without this the integrity check is skipped silently, so "bit-identical"
    would be an unverified claim on the result JSON.
    """

    def factory(rung):
        return FakeEngine(tokens=[1, 2, 3] if rung == "R2" else [9, 9, 9])

    with pytest.raises(AssertionError) as exc:
        sweep.sweep(
            engine_factory=factory,
            out_root=tmp_path,
            rungs=("R2", "R3"),
            profiles=("A-512-256",),
            concurrencies=(1,),
        )
    assert "bit-identity" in str(exc.value)
