import json

from ladder import results


def test_new_result_has_spec_shape():
    r = results.new_result("R2", "A-512-256", 8, {"gpu": "Tesla T4"}, "abc")
    for key in (
        "rung",
        "profile",
        "runner",
        "concurrency",
        "ttft_ms",
        "tpot_ms",
        "output_tokens_per_s",
        "goodput_rps",
        "peak_vram_mb",
        "achieved_bw_gbps",
        "prompt_set_sha256",
        "runs",
        "stopped_reason",
    ):
        assert key in r
    assert r["ttft_ms"] == {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    assert r["runs"] == 5
    assert r["stopped_reason"] is None


def test_summarize_median_and_iqr():
    # IQR = Q3 - Q1 via Tukey hinges: [1,2] -> 1.5, [4,5] -> 4.5
    assert results.summarize([1, 2, 3, 4, 5]) == {"median": 3.0, "iqr": 3.0}
    assert results.summarize([10, 10, 10, 10, 10]) == {"median": 10.0, "iqr": 0.0}


def test_noise_band_boundary():
    a = {"ttft_ms": {"p50": 100.0}}
    assert results.is_noise(a, {"ttft_ms": {"p50": 109.0}}) is False
    assert results.is_noise(a, {"ttft_ms": {"p50": 111.0}}) is True


def test_write_result_roundtrip(tmp_path):
    r = results.new_result("R2", "A-512-256", 8, {"gpu": "T"}, "abc")
    p = tmp_path / "r.json"
    results.write_result(p, r)
    assert json.loads(p.read_text())["rung"] == "R2"
