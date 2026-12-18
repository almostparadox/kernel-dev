# Inference Optimization Ladder — Design & Measurement Protocol

- **Date:** 2026-12-05
- **Author:** System & Kernel Engineer
- **Status:** Proposed — awaiting approval before task breakdown
- **Runner:** Kaggle Notebook, `machine_shape: NvidiaTeslaT4` (primary); Colab T4 (backup); Vast.ai (deferred rungs only)
- **Hardware facts:** T4 = sm_75, 16 GB GDDR6, 320 GB/s, FP16 tensor cores, **no BF16, no FP8, no NVFP4**

---

## 1. Objective

Produce one public, reproducible artifact: a **cumulative optimization ladder** on a single model, where every rung changes exactly one thing, and each rung carries both a latency/throughput delta and a quality delta. The deliverable is a waterfall chart plus a results table, not a single headline speedup.

The claim this supports: *each technique's contribution, isolated, on hardware anyone can re-run for free.* That is more defensible than an A100 benchmark nobody can reproduce, and it is the artifact inference teams actually screen for.

**Non-goal:** competing with datacenter serving numbers. T4 numbers are not H100 numbers and the write-up must not imply they are.

---

## 2. What the free tier forces (and why that is fine)

The T4 has no BF16, no FP8, and no NVFP4, so several 2026 techniques are **structurally unavailable** and must be cut rather than faked:

| Rung | Runnable on T4 | Reason |
|---|---|---|
| PagedAttention + continuous batching | yes | backend-agnostic |
| CUDA graphs | yes | `enforce_eager` toggle |
| N-gram / suffix speculation | yes | no draft model, no extra VRAM |
| Custom fused kernels (recompiled `sm_75`) | yes | requires `-arch=sm_75` rebuild |
| W4A16 AWQ/GPTQ weights | yes | INT4 kernels exist for sm_75 |
| Prefix caching (multi-turn) | yes | scheduler feature |
| FP8 KV cache | **no** | FP8 requires sm_89+ |
| NVFP4 weights/kernels | **no** | Blackwell-only |
| TP / EP / EP-elastic | **no** | single GPU, no interconnect |
| P/D disaggregation | **no** | needs 2+ GPUs of real bandwidth |
| Distilled student (post-training) | deferred | needs student + teacher resident; Vast.ai only |

Cutting these is a protocol strength, not a gap: the doc states *why* each is absent, which reads as engineering judgment rather than omission.

**Consequence for `03-cuda-llm-kernels`:** existing kernels target sm_80/sm_89/sm_120. Rung R5 requires an `sm_75` build path (`nvcc -gencode arch=compute_75,code=sm_75`). FlashAttention-2-class backends are unavailable on sm_75; vLLM will select its Triton attention backend.

---

## 3. Model and workload

**Model:** `Qwen2.5-1.5B-Instruct`, FP16 (≈3.1 GB weights). Rationale: fits 16 GB with room for a real concurrency sweep, is a current-generation architecture with GQA + SwiGLU + RMSNorm (so the custom-kernel rung is meaningful), and is small enough that 20 GPU-minutes covers a full sweep. A 3B secondary run is optional if quota allows; 7B+ is out of scope on this tier.

**Two workload profiles, both required.** A ladder measured only on single-turn prompts will be dismissed, and the numbers genuinely diverge:

- **Profile A — single-turn.** Fixed `ISL 512 / OSL 256`, and a second point at `ISL 4096 / OSL 128`.
- **Profile B — agentic multi-turn.** 8 turns, growing prefix, 512 new output tokens per turn, prefix shared across turns. This is the only profile where prefix caching (R7) and suffix speculation (R4) show their real value.

**Decode shape:** greedy (`temperature=0`) for all rungs so the token stream is comparable across rungs.

---

## 4. The ladder

Rungs are **cumulative**: R*n* runs with R*0..n-1* applied, so each delta is attributable to exactly one change. Report both `Δ vs previous rung` and `Δ vs R0` (the waterfall).

| Rung | Change applied | Expected effect | Quality gate |
|---|---|---|---|
| **R0** | HF `transformers`, eager, `batch=1`, no KV-cache reuse | baseline | reference |
| **R1** | + KV cache + static batching at `batch=N` | large TTFT/throughput gain | token-identical to R0 |
| **R2** | vLLM default (PagedAttention, continuous batching), `enforce_eager=True` | the big step | token-identical on greedy slice |
| **R3** | + CUDA graphs (`enforce_eager=False`) | TPOT ↓ at small batch | **bit-identical required** |
| **R4** | + n-gram/suffix speculative decoding | TPOT ↓ on Profile B | token-identical on greedy slice |
| **R5** | + custom fused RMSNorm/SwiGLU (`sm_75` build) | operator-level µs ↓ | ≤1e-2 max-abs diff vs R4 |
| **R6** | + W4A16 AWQ weights | VRAM ↓ → concurrency ↑ | GSM8K/MMLU delta reported, never hidden |
| **R7** | + prefix caching | TTFT ↓ on Profile B only | token-identical |
| **R8** | + scheduler tuning (`max_num_batched_tokens`, chunked prefill) | goodput ↑ at SLO | token-identical |
| **R9** | *deferred:* distilled student, same ladder re-run | model-level | full eval |

R3 is the integrity rung: CUDA graphs must be **bit-identical**, so any divergence there is a harness bug, not a finding. R5 is the only rung allowed numerical drift, and it is bounded and reported.

---

## 5. Measurement protocol

### 5.1 Metrics (all rungs, both profiles)
- `ttft_ms` — p50 / p95 / p99
- `tpot_ms` — p50 / p95 (inter-token latency, excluding TTFT)
- `output_tokens_per_s` — aggregate
- `goodput_rps` — requests completed while meeting SLO
- `peak_vram_mb`
- `achieved_bw_gbps` — fraction of 320 GB/s ceiling (ties results back to the roofline work in `03-cuda-llm-kernels`)

**SLO, fixed before any run (must not be tuned to flatter a rung):** `TTFT ≤ 2000 ms` and `TPOT ≤ 50 ms`.

### 5.2 Concurrency sweep
`1, 2, 4, 8, 16, 32` — stop escalating a rung at the first point that OOMs or breaches 2× SLO, and record the stopping reason.

### 5.3 Statistics
Discard 1 warmup run, then **5 measured runs**, report **median + IQR**. Never report a single run. A rung whose IQR overlaps the previous rung's is reported as "no measurable effect" — that is a valid finding and belongs in the chart.

### 5.4 Controls
- Harness: **GuideLLM 0.8.1** with explicit synthetic profiles — not a hand-rolled timing loop.
- Record per run: `vllm` version, CUDA wheel version, driver, GPU name, device capability `(7,5)`, clocks, Kaggle notebook version slug.
- Fixed prompt set, committed, hashed; the hash goes in every result JSON.
- Foreign-noise control: T4 is a shared cloud part; if two identical R2 runs differ by >10% p50 TTFT, the session is quarantined and re-run rather than reported.

### 5.5 Quota budget
Kaggle allows ~30 GPU-h/week. Budget **≤20 GPU-h total**, ≤25 min per rung-profile sweep. A rung that cannot fit the budget gets cut from the ladder, not given a looser protocol.

### 5.6 Persistence (free tier is ephemeral)
Every rung writes `/kaggle/working/results/<rung>__<profile>.json` and commits the notebook version immediately, so a number is always traceable to the code that produced it. Results are mirrored into this repo under `04-inference-ladder/results/`. A rung with no committed JSON does not exist.

### 5.7 Hard gate before any measurement

Pays for a known failure: pointing `docker_image` at a CPU image silently allocates a `gpus 0` runner despite `enable_gpu: true`, which burns the session on CPU and times out (38 of 41 `docker_image` pins across this workspace point at CPU `kaggle-images` digests). Two mitigations, in order:

**Unit trap, verified the expensive way (run 1, 2026-12-05):** the first pushed run failed the gate with `VRAM below 16 GB: 14.6 GiB`. The T4's 16 GB is a decimal datasheet figure; `torch` reports `15608225792` bytes = 14.5 GiB, so a 15 GiB threshold rejects the actual hardware. The threshold is **14 GiB**, with a regression test pinned to the real reported byte count.

1. **Emit no `docker_image` key at all** in this project's `kernel-metadata.json`. Note that `tools/kaggle_client.push_kernel` does not forward the key, so the trap is reachable only via the official Kaggle CLI/UI — absence is the durable fix.
2. The runtime gate below, as second line of defence.

```python
import torch

def assert_t4():
    assert torch.cuda.is_available(), "CUDA unavailable: runner allocated without GPU (check docker_image)"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    assert "T4" in name, f"unexpected GPU: {name}"
    assert cap == (7, 5), f"unexpected compute capability: {cap} — sm_75 build assumed"
    assert torch.cuda.get_device_properties(0).total_memory > 14 * 1024**3, "VRAM below 14 GiB (16 GB decimal)"
    return name, cap
```

### 5.8 Result schema

```python
RESULT = {
    "rung": "R2",
    "profile": "A-512-256",
    "runner": {"gpu": "Tesla T4", "capability": [7, 5], "vllm": "0.34.0"},
    "concurrency": 8,
    "ttft_ms": {"p50": 0.0, "p95": 0.0, "p99": 0.0},
    "tpot_ms": {"p50": 0.0, "p95": 0.0},
    "output_tokens_per_s": 0.0,
    "goodput_rps": 0.0,
    "peak_vram_mb": 0,
    "achieved_bw_gbps": 0.0,
    "prompt_set_sha256": "",
    "runs": 5,
    "stopped_reason": None,
}
```

---

## 6. Known risks

1. **vLLM on sm_75 is the fragile path.** No FlashAttention-2, no FP8. If the wheel or a backend refuses sm_75, fall back to the Triton attention backend and document the substitution — do not silently swap to a different engine, or the ladder stops being one ladder.
2. **R6 quality loss may exceed usefulness.** If W4A16 costs more than ~2 points on the eval slice, report it as a rejected rung. A ladder that shows a technique *failing* its cost/benefit is more credible than one where everything wins.
3. **T4 variance.** Shared-partition noise can swamp R3/R5 deltas. The 10% quarantine rule in 5.4 exists for this; do not relax it to rescue a clean-looking chart.
4. **Scope creep into post-training.** R9 is explicitly deferred. On-policy distillation needs student and teacher resident simultaneously and does not fit 16 GB; it is a separate Vast.ai project.

---

## 7. Task breakdown (proposed, not started)

- [ ] **T1 — Kaggle project scaffold.** `~/Private/kaggle-workspace/inference-ladder/` (flat, at workspace root) with `kernel-metadata.json` (`machine_shape: NvidiaTeslaT4`, `is_private: true`, `enable_gpu: true`, **`docker_image` key absent**), generator script and push script cloned from the `gpu-kernel-optimization` pattern. Deliverable: a pushed notebook whose first cell is the §5.7 gate and prints the T4 identity.
- [ ] **T2 — Prompt sets + hashing.** Committed Profile A and B prompt files, one hash per set, asserted in the gate cell.
- [ ] **T3 — Harness.** GuideLLM invocation wrapper + `RESULT` writer + median/IQR aggregation. Deliverable: two identical R2 runs that agree within the 10% noise rule.
- [ ] **T4 — R0..R3.** Baseline and the two big steps plus CUDA graphs, both profiles. Deliverable: 8 result JSONs where R3 is bit-identical to R2.
- [ ] **T5 — R4..R5.** Suffix speculation and the `sm_75` kernel rebuild. Deliverable: results + a documented max-abs numerical diff for R5.
- [ ] **T6 — R6..R8.** W4A16, prefix caching, scheduler tuning. Deliverable: full ladder table + eval-slice quality deltas.
- [ ] **T7 — Waterfall chart + write-up.** One chart, one table, one methodology section stating what was cut and why.

---

## 8. New dependencies

⚠️ NEW DEPENDENCY SOP — pinned exact versions, verified on PyPI **2026-12-05**. Audit + pin + lockfile commit before install; record approver here.

| Package | Pinned | Role | Audit |
|---|---|---|---|
| `vllm` | `0.34.0` | serving engine under test | pending |
| `guidellm` | `0.8.1` | measurement harness | pending |
| `llmcompressor` | `0.15.0` | W4A16 AWQ checkpoints (R6) | pending |
| `lm-eval` | `0.4.13` | quality gate on eval slice | pending |

Kaggle notebooks install into an ephemeral image, so pinning happens in a committed `requirements.txt` in the notebook project directory and the installed versions are asserted in the gate cell.
