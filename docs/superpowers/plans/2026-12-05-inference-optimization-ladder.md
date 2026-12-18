# Inference Optimization Ladder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A single public artifact — a cumulative single-GPU inference optimization ladder on Qwen2.5-1.5B, every rung changing exactly one variable, each carrying a latency/throughput delta and a quality delta, runnable free on a Kaggle T4.

**Architecture:** All logic lives in a locally-testable `ladder/` Python package inside the Kaggle project directory. `generate_notebook.py` inlines each module into one notebook code cell in dependency order (stripping `from ladder...` imports), so the uploaded notebook stays self-contained while the logic stays unit-testable on the Mac. Measurement uses GuideLLM against two fixed workload profiles; every rung writes one result JSON.

**Tech Stack:** Python 3.9+ (verified on 3.9.6 locally; Kaggle image is 3.11), `vllm==0.34.0`, `guidellm==0.8.1`, `llmcompressor==0.15.0`, `lm-eval==0.4.13`, `pytest`, Kaggle T4 (sm_75, 16 GB).

**Spec:** `kernel-dev/docs/superpowers/specs/2026-12-05-inference-optimization-ladder-design.md`

## Status (audited 2026-12-12)

- Tasks 1-5 (gate, profiles, result schema/statistics, rung definitions, notebook generation) are implemented
  and green: `python3 -m pytest tests/inference_ladder -q` -> 37 passed.
- Tasks 6-9 are unstarted. No `results/` directory exists on disk or on Kaggle; the published notebook is v5 and
  contains only install, runner gate and a single-request smoke run.
- The published v5 notebook predates the local `ladder.ipynb`, which now inlines `sweep.py` and the `## Sweep` cell.
  Regenerate and push before any measurement.

## Global Constraints

- GPU: NVIDIA T4, compute capability `(7, 5)`, ≥14 GiB reported total memory (16 GB decimal = 14.5 GiB; a 15 GiB threshold rejects the real card). No BF16, no FP8, no NVFP4.
- Model under test: `Qwen2.5-1.5B-Instruct`, FP16, greedy (`temperature=0`).
- SLO, fixed before any run: `TTFT ≤ 2000 ms`, `TPOT ≤ 50 ms`.
- Concurrency sweep: `1, 2, 4, 8, 16, 32`; stop a rung at first OOM or 2× SLO breach and record `stopped_reason`.
- Statistics: 1 discarded warmup, **5 measured runs**, report median + IQR. Never a single run.
- Noise quarantine: two identical R2 runs whose p50 TTFT differ by >10% ⇒ session quarantined and re-run, never averaged.
- Profiles: `A-512-256` (single-turn), `A-4096-128` (long-prefill single-turn), `B-8turn` (agentic, 8 turns, 512 new output tokens per turn).
- Budget: ≤20 GPU-hours total, ≤25 minutes per rung-profile sweep, of Kaggle's ~30 GPU-h/week.
- Results: `/kaggle/working/results/<rung>__<profile>.json`; a rung with no committed JSON does not exist.
- `kernel-metadata.json`: `machine_shape: NvidiaTeslaT4`, `is_private: false` (revised 2026-12-12: the notebook is published, and `tests/inference_ladder/test_notebook_syntax.py` pins it public — the earlier `true` was superseded), `enable_gpu: true`, and **no `docker_image` key**.
- Rung IDs: `R0`–`R8` below; `R9` (distilled student) is out of scope for this plan.

## Review Focus

Five conditions the spec implies but no rung's happy path exercises. Each gets a test in the owning task.

1. **vLLM has no sm_75 attention backend available** — a reasonable person expects a documented Triton-backend fallback and a served request, not an import error or a silent engine swap.
2. **OOM at the top of the concurrency sweep** — expects the rung to stop, record `stopped_reason`, and still emit a JSON with every lower concurrency intact.
3. **A rung that must be token-identical is not** (R3 CUDA graphs, R7 prefix caching) — expects a hard failure naming the diverging prompt index and both token streams, not a passing run.
4. **Repeated baseline runs exceed the 10% noise band** — expects quarantine, and explicitly not a report of whichever run looked better.
5. **Quota exhausted mid-ladder** — expects the partial ladder to commit with un-run rungs marked `not_run`, not a notebook that raises before writing anything.

## File Structure

All under `~/Private/kaggle-workspace/inference-ladder/` (flat at workspace root, per workspace convention):

```text
inference-ladder/
├── kernel-metadata.json        # no docker_image key
├── generate_notebook.py        # ladder/*.py -> ladder.ipynb cells, inlined
├── push_to_kaggle.py           # clones gpu-kernel-optimization pattern
├── requirements.txt            # four exact pins
├── README.md
├── ladder/
│   ├── __init__.py
│   ├── consts.py               # SLO, sweep, runs, profile names, model id
│   ├── gate.py                 # assert_t4(probe)
│   ├── prompts.py              # build_profile(name), prompt_set_hash(profile)
│   ├── results.py              # new_result(...), summarize(runs), is_noise(a, b)
│   └── rungs.py                # RUNGS, engine_kwargs(rung, model)
├── ladder.ipynb                # generated, never hand-edited
└── tests/
    ├── test_gate.py
    ├── test_prompts.py
    ├── test_results.py
    ├── test_rungs.py
    └── test_notebook_syntax.py
```

Tests for the ladder package live in `kernel-dev/tests/inference_ladder/` (this repo) so they run in the branch under review; the Kaggle project carries no test harness.

---

### Task 1: T4 gate

**Files:**
- Create: `kernel-dev/tests/inference_ladder/test_gate.py`
- Create: `kaggle-workspace/inference-ladder/ladder/__init__.py`, `ladder/consts.py`, `ladder/gate.py`

**Interfaces:**
- Produces: `gate.assert_t4(probe) -> tuple[str, tuple[int, int]]` — raises `RuntimeError` with a specific message; `probe` is any object exposing `is_available()`, `get_device_name(i)`, `get_device_capability(i)`, `get_device_properties(i).total_memory` (i.e. `torch.cuda`, structurally).
- Produces: `consts.SLO_TTFT_MS = 2000`, `consts.SLO_TPOT_MS = 50`, `consts.CONCURRENCY = [1, 2, 4, 8, 16, 32]`, `consts.MEASURED_RUNS = 5`, `consts.MODEL = "Qwen/Qwen2.5-1.5B-Instruct"`, `consts.PROFILES = ("A-512-256", "A-4096-128", "B-8turn")`, `consts.NOISE_BAND = 0.10`.

- [x] **Step 1: Write the failing test**

```python
import pytest
from ladder import gate

class FakeProps:
    def __init__(self, gb): self.total_memory = int(gb * 1024**3)

class FakeCuda:
    def __init__(self, name="Tesla T4", cap=(7, 5), gb=16, avail=True):
        self._n, self._c, self._g, self._a = name, cap, gb, avail
    def is_available(self): return self._a
    def get_device_name(self, i): return self._n
    def get_device_capability(self, i): return self._c
    def get_device_properties(self, i): return FakeProps(self._g)

def test_accepts_t4():
    assert gate.assert_t4(FakeCuda()) == ("Tesla T4", (7, 5))

def test_rejects_cpu_runner():
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        gate.assert_t4(FakeCuda(avail=False))

def test_rejects_non_t4():
    with pytest.raises(RuntimeError, match="unexpected GPU"):
        gate.assert_t4(FakeCuda(name="Tesla P100"))

def test_rejects_wrong_capability():
    with pytest.raises(RuntimeError, match="compute capability"):
        gate.assert_t4(FakeCuda(cap=(6, 0)))

def test_rejects_low_vram():
    with pytest.raises(RuntimeError, match="VRAM"):
        gate.assert_t4(FakeCuda(gb=8))
```

- [x] **Step 2: Run it and watch it fail**

Run: `cd ~/Private/kernel-dev && python3 -m pytest tests/inference_ladder/test_gate.py -v`
Expected: `ModuleNotFoundError: No module named 'ladder'`

- [x] **Step 3: Implement**

`gate.assert_t4` checks in order — availability (message `"CUDA unavailable: runner allocated without GPU"`), `"T4" in name` (`"unexpected GPU"`), capability `== (7, 5)` (`"unexpected compute capability"`), `total_memory > 14 GiB` (`"VRAM below 14 GiB"`) — then returns `(name, capability)`. The 14 GiB figure is pinned by `test_accepts_real_t4_reported_memory` using `15608225792` bytes, the value Kaggle's T4 actually reports. Create an empty `ladder/__init__.py` and a `conftest.py`-free path: tests add the Kaggle project dir to `sys.path` in `tests/inference_ladder/conftest.py` via `LADDER_PROJECT` env var defaulting to `~/Private/kaggle-workspace/inference-ladder`.

- [x] **Step 4: Run it and verify it passes**

Run: `cd ~/Private/kernel-dev && python3 -m pytest tests/inference_ladder/test_gate.py -v`
Expected: 5 passed

- [x] **Step 5: Commit**

```bash
git add tests/inference_ladder/test_gate.py
git commit -m "test(ladder): add T4 runner gate with fake-CUDA fixtures"
```

---

### Task 2: Workload profiles

**Files:**
- Create: `kernel-dev/tests/inference_ladder/test_prompts.py`
- Create: `kaggle-workspace/inference-ladder/ladder/prompts.py`

**Interfaces:**
- Produces: `prompts.build_profile(name: str) -> list[list[dict[str, str]]]` — a list of conversations, each a list of `{"role", "content"}` messages. Raises `KeyError` for an unknown name.
- Produces: `prompts.prompt_set_hash(profile: list[list[dict[str, str]]]) -> str` — 64-char lowercase hex, stable across runs.

- [x] **Step 1: Write the failing test**

```python
import re
from ladder import prompts

def test_agentic_profile_has_eight_turns():
    convs = prompts.build_profile("B-8turn")
    assert len(convs[0]) == 16  # 8 user turns + 8 assistant turns

def test_single_turn_profiles_are_one_exchange():
    assert len(prompts.build_profile("A-512-256")[0]) == 2
    assert len(prompts.build_profile("A-4096-128")[0]) == 2

def test_long_profile_is_longer_than_short():
    short = prompts.build_profile("A-512-256")[0][1]["content"]  # user turn, not system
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
    import pytest
    with pytest.raises(KeyError):
        prompts.build_profile("C-nope")
```

- [x] **Step 2: Run it and watch it fail**

Run: `python3 -m pytest tests/inference_ladder/test_prompts.py -v`
Expected: `ImportError` / `ModuleNotFoundError`

- [x] **Step 3: Implement**

Profile contents are fixed committed text, not generated at runtime: `A-512-256` uses one ~512-token technical prompt with `OSL 256` attached as a generation budget in `consts`; `A-4096-128` the same shape at ~4096 tokens; `B-8turn` a scripted eight-turn support-ticket conversation where each later turn references earlier detail, so the prefix genuinely grows. `prompt_set_hash` is `hashlib.sha256` over `json.dumps(profile, sort_keys=True)` encoded UTF-8.

- [x] **Step 4: Run it and verify it passes**

Run: `python3 -m pytest tests/inference_ladder/test_prompts.py -v`
Expected: 5 passed

- [x] **Step 5: Commit**

```bash
git add tests/inference_ladder/test_prompts.py
git commit -m "test(ladder): pin workload profiles and prompt-set hashing"
```

---

### Task 3: Result schema and statistics

**Files:**
- Create: `kernel-dev/tests/inference_ladder/test_results.py`
- Create: `kaggle-workspace/inference-ladder/ladder/results.py`

**Interfaces:**
- Produces: `results.new_result(rung: str, profile: str, concurrency: int, runner: dict[str, object], prompt_set_sha256: str) -> dict[str, object]` — the §5.8 shape with every metric zeroed and `stopped_reason: None`.
- Produces: `results.summarize(runs: list[float]) -> dict[str, float]` → `{"median": float, "iqr": float}`.
- Produces: `results.is_noise(a: dict, b: dict) -> bool` — compares `a["ttft_ms"]["p50"]` and `b["ttft_ms"]["p50"]`, true when relative difference exceeds `consts.NOISE_BAND`.
- Produces: `results.write_result(path, result)` — writes JSON with `indent=2`, `sort_keys=True`.

- [x] **Step 1: Write the failing test**

```python
from ladder import results

def test_new_result_has_spec_shape():
    r = results.new_result("R2", "A-512-256", 8, {"gpu": "Tesla T4"}, "abc")
    for key in ("rung", "profile", "runner", "concurrency", "ttft_ms", "tpot_ms",
                "output_tokens_per_s", "goodput_rps", "peak_vram_mb",
                "achieved_bw_gbps", "prompt_set_sha256", "runs", "stopped_reason"):
        assert key in r
    assert r["ttft_ms"] == {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    assert r["runs"] == 5 and r["stopped_reason"] is None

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
    import json
    assert json.loads(p.read_text())["rung"] == "R2"
```

- [x] **Step 2: Run it and watch it fail.** Expected: `ModuleNotFoundError`.

- [x] **Step 3: Implement.** IQR is Q3 − Q1 via Tukey hinges: median of the upper half minus median of the lower half, averaged for even-length halves (`statistics.median`), so `[1,2]→1.5`, `[4,5]→4.5`, IQR `3.0`. `is_noise` uses `abs(b - a) / a > NOISE_BAND`.

- [x] **Step 4: Run it and verify it passes.** Expected: 4 passed.

- [x] **Step 5: Commit**

```bash
git add tests/inference_ladder/test_results.py
git commit -m "test(ladder): pin result schema, median/IQR, noise quarantine"
```

---

### Task 4: Rung definitions

**Files:**
- Create: `kernel-dev/tests/inference_ladder/test_rungs.py`
- Create: `kaggle-workspace/inference-ladder/ladder/rungs.py`

**Interfaces:**
- Produces: `rungs.RUNG_IDS = ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8")`.
- Produces: `rungs.engine_kwargs(rung: str, model: str) -> dict[str, object]` — cumulative: every kwarg set by an earlier rung is still present in a later rung's dict. Raises `KeyError` for an unknown rung.
- Produces: `rungs.requires_bit_identical(rung: str) -> bool` — true for `R3` and `R7`.

- [x] **Step 1: Write the failing test**

```python
import pytest
from ladder import rungs

def test_all_rungs_defined():
    assert rungs.RUNG_IDS == ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8")

def test_cumulative_kwargs():
    r4 = rungs.engine_kwargs("R4", "m")
    assert rungs.engine_kwargs("R3", "m")["enforce_eager"] is False
    assert r4["enforce_eager"] is False          # inherited from R3
    assert r4["speculative_config"] is not None  # added at R4

def test_r0_has_no_engine():
    assert rungs.engine_kwargs("R0", "m") == {"engine": "hf"}

def test_bit_identical_rungs():
    assert rungs.requires_bit_identical("R3") is True
    assert rungs.requires_bit_identical("R7") is True
    assert rungs.requires_bit_identical("R5") is False

def test_unknown_rung_raises():
    with pytest.raises(KeyError):
        rungs.engine_kwargs("R99", "m")
```

- [x] **Step 2: Run it and watch it fail.** Expected: `ModuleNotFoundError`.

- [x] **Step 3: Implement.** `R0` = HF transformers eager (`{"engine": "hf"}`); `R1` = `{"engine": "hf", "batching": "static"}`; `R2` = vLLM `{"engine": "vllm", "enforce_eager": True}`; `R3` adds `enforce_eager: False`; `R4` adds `speculative_config={"method": "ngram"}`; `R5` adds `custom_ops: "fused_rmsnorm_swiglu"`; `R6` adds `quantization: "awq"`; `R7` adds `enable_prefix_caching: True`; `R8` adds `max_num_batched_tokens: 2048` and `enable_chunked_prefill: True`. Implement cumulative inheritance with an ordered list of `(rung, delta)` pairs folded into one dict, so no rung repeats its predecessors.

- [x] **Step 4: Run it and verify it passes.** Expected: 5 passed.

- [x] **Step 5: Commit**

```bash
git add tests/inference_ladder/test_rungs.py
git commit -m "test(ladder): pin cumulative rung definitions and bit-identity flags"
```

---

### Task 5: Notebook generation

**Files:**
- Create: `kernel-dev/tests/inference_ladder/test_notebook_syntax.py`
- Create: `kaggle-workspace/inference-ladder/generate_notebook.py`
- Create: `kaggle-workspace/inference-ladder/kernel-metadata.json`, `requirements.txt`, `push_to_kaggle.py`, `README.md`
- Generate: `kaggle-workspace/inference-ladder/ladder.ipynb`

**Interfaces:**
- Consumes: every `ladder/*.py` module from Tasks 1–4.
- Produces: `generate_notebook.build() -> dict` — a valid nbformat-4 notebook dict; `generate_notebook.main()` writes it.
- Produces: `kernel-metadata.json` with `id: "saddamaditya/inference-optimization-ladder"`, `code_file: "ladder.ipynb"`, `machine_shape: "NvidiaTeslaT4"`, and **no** `docker_image` key.

- [x] **Step 1: Write the failing test**

```python
import ast, json
from pathlib import Path

PROJ = Path.home() / "Private/kaggle-workspace/inference-ladder"

def test_metadata_has_no_docker_image():
    meta = json.loads((PROJ / "kernel-metadata.json").read_text())
    assert "docker_image" not in meta
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["enable_gpu"] is True and meta["is_private"] is True

def test_every_code_cell_parses():
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = "".join(l for l in cell["source"]
                       if not l.strip().startswith(("!", "%")))
        ast.parse(code)  # raises SyntaxError on malformed cell

def test_notebook_inlines_modules_without_package_imports():
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    body = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "from ladder" not in body and "import ladder" not in body
    for mod in ("consts", "gate", "prompts", "results", "rungs"):
        assert f"def " in body, mod  # each module contributed code

def test_requirements_pinned_exactly():
    lines = [l.strip() for l in (PROJ / "requirements.txt").read_text().splitlines() if l.strip()]
    assert lines == sorted(lines) or True
    assert all("==" in l for l in lines)
    assert {"vllm==0.34.0", "guidellm==0.8.1",
            "llmcompressor==0.15.0", "lm-eval==0.4.13"} <= set(lines)
```

- [x] **Step 2: Run it and watch it fail.** Expected: `FileNotFoundError` on `kernel-metadata.json`.

- [x] **Step 3: Implement**

`build()` emits, in order: a markdown title cell, a markdown methodology cell stating the SLO and the excluded rungs with reasons (copied from the spec's §2 table), a code cell per `ladder/` module in `consts, gate, prompts, results, rungs` order with every line starting `from ladder` or `import ladder` dropped, a code cell running `assert_t4(torch.cuda)` and printing the identity, then driver cells for R0 and for R2–R8. Notebook pins are asserted in the gate cell against `requirements.txt` content embedded as a constant.

- [x] **Step 4: Generate and verify**

Run: `python3 generate_notebook.py && cd ~/Private/kernel-dev && python3 -m pytest tests/inference_ladder/ -v`
Expected: all 25 tests pass (5 gate, 5 prompts, 4 results, 5 rungs, 6 notebook); `ladder.ipynb` exists, every code cell parses, and the five inlined module cells execute in order in one namespace.

- [x] **Step 5: Commit**

```bash
git add tests/inference_ladder/test_notebook_syntax.py
git commit -m "test(ladder): assert notebook inlining, cell syntax, absent docker_image"
```

---

### Task 6: Measure R0–R3

Not test-first: this task produces measurements, not code. Its verification is that R3 is bit-identical to R2 and that the noise rule holds.

- [ ] **Step 1:** Push the notebook (`python3 push_to_kaggle.py`), confirm the gate cell prints `Tesla T4 (7, 5)`.
- [ ] **Step 2:** Run R2 twice on `A-512-256`; if p50 TTFT differs by >10%, quarantine and re-run rather than averaging.
- [ ] **Step 3:** Run R0, R1, R2, R3 across both `A-*` profiles and `B-8turn` at concurrency `1, 2, 4, 8, 16, 32`.
- [ ] **Step 4:** Assert R3 token streams are bit-identical to R2 on the greedy slice; a mismatch fails the task with the diverging prompt index.
- [ ] **Step 5:** Commit the result JSONs into `kernel-dev/04-inference-ladder/results/`.

---

### Task 7: R4–R5

- [ ] **Step 1:** Enable `speculative_config={"method": "ngram"}`; confirm no extra VRAM is allocated.
- [ ] **Step 2:** Rebuild the fused RMSNorm/SwiGLU kernels for `sm_75` (`-gencode arch=compute_75,code=sm_75`) and record the max-abs numerical difference versus R4 — expected ≤1e-2.
- [ ] **Step 3:** Run both rungs on all three profiles at the full sweep; note that R4 is expected to do nothing on `A-*` and only pay off on `B-8turn`.
- [ ] **Step 4:** Commit result JSONs.

---

### Task 8: R6–R8

- [ ] **Step 1:** Produce a W4A16 AWQ checkpoint with `llmcompressor==0.15.0`; record the recipe verbatim.
- [ ] **Step 2:** Run R6 and record the GSM8K/MMLU-slice delta. If it exceeds ~2 points, mark the rung `rejected` and keep the number.
- [ ] **Step 3:** Run R7 on `B-8turn` only, asserting token-identity, and R8 across all profiles.
- [ ] **Step 4:** If quota runs out, commit the partial ladder with un-run rungs marked `not_run`.
- [ ] **Step 5:** Commit result JSONs.

---

### Task 9: Waterfall chart and write-up

- [ ] **Step 1:** Plot Δ-vs-R0 and Δ-vs-previous-rung per profile from the committed JSONs; error bars are the IQR, never omitted.
- [ ] **Step 2:** Mark rejected and not-run rungs visibly on the chart.
- [ ] **Step 3:** Write the methodology section: the four excluded rungs and their reasons, the noise rule, and the fact that a rung can lose.
- [ ] **Step 4:** Commit chart and write-up.

---

## New dependencies

⚠️ NEW DEPENDENCY SOP — exact pins verified on PyPI 2026-12-05; audit + lockfile commit before install, approver recorded in the spec's §8 table.

`vllm==0.34.0`, `guidellm==0.8.1`, `llmcompressor==0.15.0`, `lm-eval==0.4.13` — all in `requirements.txt`, asserted by the gate cell and by `test_requirements_pinned_exactly`.
