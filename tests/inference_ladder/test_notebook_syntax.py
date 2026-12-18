import ast
import json
from pathlib import Path

PROJ = Path.home() / "Private/kaggle-workspace/inference-ladder"


def test_metadata_has_no_docker_image():
    meta = json.loads((PROJ / "kernel-metadata.json").read_text())
    assert "docker_image" not in meta
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["enable_gpu"] is True
    assert meta["is_private"] is False  # public: green run + real numbers
    assert meta["code_file"] == "ladder.ipynb"


def test_every_code_cell_parses():
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    errors = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = "".join(
            line
            for line in cell["source"]
            if not line.strip().startswith(("!", "%"))
        )
        try:
            ast.parse(code)
        except SyntaxError as exc:
            errors.append(f"cell {idx}: {exc}")
    assert not errors, "\n".join(errors)


def test_notebook_inlines_modules_without_package_imports():
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    body = "".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )
    assert "from ladder" not in body
    assert "import ladder" not in body
    for symbol in (
        "assert_t4",
        "build_profile",
        "prompt_set_hash",
        "new_result",
        "engine_kwargs",
        "requires_bit_identical",
        "sweep",
        "SLO_TTFT_MS",
    ):
        assert symbol in body, f"{symbol} missing from generated notebook"


def test_requirements_pinned_exactly():
    lines = [
        line.strip()
        for line in (PROJ / "requirements.txt").read_text().splitlines()
        if line.strip()
    ]
    assert all("==" in line for line in lines)
    assert {
        "vllm==0.34.0",
        "guidellm==0.8.1",
        "llmcompressor==0.15.0",
        "lm-eval==0.4.13",
    } <= set(lines)


def test_requirements_match_consts():
    sys_path_added = str(PROJ) not in __import__("sys").path
    if sys_path_added:
        __import__("sys").path.insert(0, str(PROJ))
    from ladder import consts

    lines = {
        line.strip()
        for line in (PROJ / "requirements.txt").read_text().splitlines()
        if line.strip()
    }
    assert set(consts.REQUIREMENTS) == lines


def test_inlined_cells_execute_in_order():
    """The real risk of import-stripping: cross-module names must resolve.

    Executes the five inlined module cells in notebook order in one namespace
    and then exercises the public API through that namespace only.
    """
    import types

    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    module_cells = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        body = "".join(cell["source"])
        if "from ladder" in body or "import ladder" in body:
            raise AssertionError("un-inlined package import in a code cell")
        if "import torch" in body or "from vllm" in body:
            continue  # gate/smoke cells need the Kaggle runtime
        if "pip" in body and "install" in body:
            continue  # install cell, exercised by test_install_cell_precedes_gate
        module_cells.append(body)

    assert len(module_cells) == 6, f"expected 6 inlined modules, got {len(module_cells)}"

    namespace = {"__name__": "ladder_inlined"}
    for index, body in enumerate(module_cells):
        exec(compile(body, f"<cell {index}>", "exec"), namespace)

    for symbol in ("assert_t4", "build_profile", "new_result", "engine_kwargs", "REQUIREMENTS"):
        assert symbol in namespace, f"{symbol} not defined after inlining modules"

    profile = namespace["build_profile"]("A-512-256")
    digest = namespace["prompt_set_hash"](profile)
    result = namespace["new_result"]("R2", "A-512-256", 8, {"gpu": "Tesla T4"}, digest)
    assert result["runs"] == 5
    assert namespace["engine_kwargs"]("R3", "m")["enforce_eager"] is False
    assert namespace["requires_bit_identical"]("R3") is True


def test_install_cell_precedes_gate():
    """The gate asserts pins are installed; something must install them first.

    requirements.txt is not uploaded to Kaggle (only ladder.ipynb is), so the
    install must be driven by the inlined REQUIREMENTS constant.
    """
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    install_idx = [i for i, b in enumerate(code) if "pip" in b and "install" in b]
    assert install_idx, "no pip install cell in the notebook"
    gate_idx = next(i for i, b in enumerate(code) if "assert_t4(torch.cuda)" in b)

    first = install_idx[0]
    assert first < gate_idx, f"install cell at {first} comes after gate at {gate_idx}"
    assert "REQUIREMENTS" in code[first], "install cell must use the inlined REQUIREMENTS"


def test_runtime_requirements_are_a_pinned_subset():
    """The notebook installs only what it imports; the rest come with later tasks."""
    from ladder import consts

    assert consts.RUNTIME_REQUIREMENTS, "runtime subset must not be empty"
    assert set(consts.RUNTIME_REQUIREMENTS) <= set(consts.REQUIREMENTS)
    assert all("==" in r for r in consts.RUNTIME_REQUIREMENTS)


def test_install_cell_uses_runtime_subset_and_does_not_hide_pip_errors():
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    install = next(b for b in code if "pip" in b and "install" in b)
    assert "RUNTIME_REQUIREMENTS" in install
    assert "--quiet" not in install, "quiet pip hides the reason a run failed"
    assert "stderr" in install or "capture_output" in install, "pip output must be surfaced"
    gate = next(b for b in code if "assert_t4(torch.cuda)" in b)
    assert "RUNTIME_REQUIREMENTS" in gate


def test_install_cell_reprocesses_site_dirs_for_pth_packages():
    """.pth side effects do not apply to a running interpreter.

    nvidia-cutlass-dsl installs only a .pth that injects its dsl_packages dir.
    pip runs mid-session, so the cell must re-process site dirs and then prove
    `import cutlass` works — failing there, not 40s into engine startup.
    """
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    install = next(b for b in code if "pip" in b and "install" in b)
    assert "addsitedir" in install, "must re-process site dirs after installing"
    assert "import cutlass" in install, "must fail fast if cutlass is unimportable"
    assert "invalidate_caches" in install


def test_notebook_engine_releases_vram_between_rungs():
    """Four leaked engines OOM'd R3; the adapter must hand memory back."""
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "def close(self):" in source, "engine adapter exposes close()"
    for call in ["destroy_model_parallel", "destroy_distributed_environment", "empty_cache"]:
        assert call in source, f"teardown calls {call}"


def test_engine_factory_does_not_reuse_a_closed_engine():
    """The sweep closes every engine it is handed; a cache would serve a dead one.

    v7 died with AttributeError: 'NoneType' object has no attribute 'generate'
    because _engine_for cached one adapter per rung and close() nulled it.
    """
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "def _engine_for(rung):" in source
    assert "_CURRENT" not in source, "a cached adapter outlives close()"


def test_vllm_engine_enables_request_stats():
    """LLM() defaults disable_log_stats=True and then out.metrics is None."""
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "disable_log_stats=False" in source
    assert "first_token_latency" in source
    for stale in ("first_token_time", "finished_time"):
        assert stale not in source, f"dead vLLM field {stale} still read"


def test_adapter_refuses_to_estimate_when_stats_are_missing():
    """The 1.3 ms TPOT in the v8 run was a wall-clock guess after metrics came back None."""
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "RequestStateStats" in source
    assert "WARNING: vLLM metrics unavailable" not in source
    assert "raise RuntimeError" in source


def test_notebook_engine_reports_peak_vram():
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "peak_vram_mb" in source
    assert "max_memory_allocated" in source
    assert "nvidia-smi" in source, "vLLM runs the engine in a child; sample device memory"


def test_hf_engine_uses_transformers_5_dtype_kwarg():
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "dtype=torch.float16" in source
    assert "torch_dtype=" not in source, "removed in transformers 5 (vLLM 0.34 pins >=5.16)"


def test_notebook_has_hf_engine_for_r0_r1():
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert "class HFEngine" in source
    assert "use_cache=self.static_batch" in source, "R0 must run without KV-cache reuse"
    assert 'engine_kwargs(rung, MODEL).get("engine") == "hf"' in source


def test_sweep_call_uses_per_profile_output_budget():
    """max_tokens=128 was hardcoded across every profile; the budget belongs to the profile."""
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    marker = "results_written = sweep("
    assert marker in source
    call = source.split(marker, 1)[1].split(")", 1)[0]
    assert "max_tokens" not in call


def test_hf_stamp_synchronizes_the_device():
    """CUDA launches are async: a stamp without a sync is launch time, not token time.

    Without the sync R0 on the 4,791-token profile reported TTFT 100.8 ms —
    ~15 TFLOP of prefill on a 65 TFLOPS T4, which is not physical.
    """
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    i = source.index("class _StampCriteria")
    chunk = source[i : i + 600]
    assert "synchronize" in chunk, "the stamp criteria must sync before stamping"
    j = source.index("def _generate_batch")
    assert "synchronize" in source[j : j + 2500], "wall time must be read after a sync"


def test_r6_uses_the_official_awq_checkpoint():
    """R6 = W4A16 AWQ weights; the vendor ships them, so no in-session quantization."""
    nb = json.loads((PROJ / "ladder.ipynb").read_text())
    source = "".join("".join(c["source"]) for c in nb["cells"])
    assert 'MODEL_AWQ = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"' in source
    assert 'accepted.get("quantization") == "awq"' in source
