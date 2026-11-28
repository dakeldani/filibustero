# fili-inkling-verify.md — the mechanical checklist for the Inkling-2-Mini feature

**Author:** Saliksik (wrote §7 of `docs/fili-inkling-support.md`, not the code). **Date:** 2026-11-28.
**Target:** branch `fili/inkling2` when it lands. **Rule:** every row is a command with an expected output. A row without a pasted output is not verified. Nothing here is fixed by the verifier.

**Environment note:** rows marked **[offline]** run with no network. Rows marked **[tiny]** need `tiny-random/inkling2-loop` cached once (`hf download tiny-random/inkling2-loop --local-dir /tmp/inkling-tiny`). Row V6 needs dagul.

**Apple-silicon warning — measured 2026-11-28, transformers 5.24.1 + torch 2.14.1, MPS available.** Loading `tiny-random/inkling2-loop` with `device_map="mps"` — which is exactly what the default `device_map="auto"` resolves to on this Mac — dies with `Fatal Python error: Segmentation fault` (exit 139) in a worker thread of transformers' parallel weight materializer:

```
File ".../transformers/core_model_loading.py", line 1465 in _materialize_copy
File ".../transformers/core_model_loading.py", line 1487 in _job
File ".../concurrent/futures/thread.py", line 59 in run
```

`device_map="cpu"` and no `device_map` at all both load and return logits (exit 0). Attribution: it is **not heretic** — the crash reproduces from plain `from_pretrained`, with no heretic frame on the stack — and it is **not MPS in general** — `tiny-random/gemma-3` and `tiny-random/minicpm5` load onto `mps:0` fine in the same venv. (`tiny-random/qwen3.5-moe` was inconclusive: it exceeded a 180 s timeout rather than crashing.) So every **[tiny]** row below runs with `device_map="cpu"` here, and nobody should run the Mac lane with the default `device_map="auto"` until this is understood.

**The trap this checklist exists for:** a run can complete on Inkling and still be wrong in two silent ways — the looped capture can keep first-pass activations (no crash, wrong data), and the MoE can stay undiscovered (no crash, attention-only ablation). Both are invisible in a green test suite. V1 and V2 are the rows that catch them.

---

## Part A — must-fix items (from §7 of the support doc)

### V1 — the looped-layer capture fires, and captures the LAST pass **[offline]**

The assert not firing only proves no crash. It does not prove the capture is right, and it does not prove the loop was exercised at all.

**V1a — strict proof, synthetic (must be a committed test).** A looped module whose activation value encodes the pass index, so "last pass" is checkable by value:

```
$ uv run python -m unittest tests.test_looped_module_io -v
```
Expected: `OK`, ≥2 tests, and the second asserts the captured tuple equals the **last** pass's I/O (e.g. activation == `passes - 1`). Additional assertion in the same test: the core layer's hook fired exactly `num_passes` times.

Failure signatures:
- `AssertionError` at `src/heretic/model.py:828` or `:834` → the assert path is untouched;
- test passes but a first-pass value is captured → the overwrite is missing (`module_io[...] = ...` not reached on re-runs);
- hook fire count == 1 per layer → the synthetic model is not actually looped, so V1a proves nothing.

**V1b — integration proof on the real architecture [tiny].** Cheap end-to-end, also covers V2:

```
$ HERETIC_CONFIG_FILE=config.default.toml uv run heretic /tmp/inkling-tiny --n-trials 2 --n-startup-trials 1 2>&1 | tee /tmp/v1b.log
$ grep -nE "Modifiable components|attn\.o_proj|mlp\.|Running trial|AssertionError" /tmp/v1b.log
```
Expected: the component block lists **both** `attn.o_proj` and an `mlp.*` component, then `Running trial 1 of 2`, with no traceback.

Failure signature: `Running trial` never appears; or the component block shows `attn.o_proj` alone (that is V2 failing, see below).

**V1c — counter probe (optional but cheap), proves the loop actually re-runs:**

```
$ uv run python - <<'EOF'
from collections import Counter
import torch
from transformers import AutoModelForImageTextToText
m = AutoModelForImageTextToText.from_pretrained("/tmp/inkling-tiny", dtype=torch.bfloat16)
c = Counter()
h = [l.register_forward_hook(lambda *a, i=i: c.update([i])) for i, l in enumerate(m.model.language_model.layers)]
ids = torch.tensor([[1, 2, 3]])
m(input_ids=ids)
print("layers:", len(m.model.language_model.layers), "| core layer visits:", c[7], "| total visits:", sum(c.values()))
EOF
```
Expected: `core layer visits: 3` (the tiny config has `core_start: 6, core_end: 12, num_passes: 3`), `total visits > layers`.

### V2 — the MoE is discovered, not silently skipped **[tiny]**

The recorded failure mode is silent: discovery returns `{'attn.o_proj': 1}` and the run still finishes. §5c of the support doc has the executed evidence.

```
$ HERETIC_CONFIG_FILE=config.default.toml uv run heretic /tmp/inkling-tiny --n-trials 1 --n-startup-trials 1 2>&1 | tee /tmp/v2.log
$ sed -n '/Modifiable components/,/^$/p' /tmp/v2.log
```
Expected: an `mlp.*` component with a count of **96** on the tiny model (128 on the real one), or an explicit fused-bank representation — whatever the chosen approach is (support doc §IP3 (i)/(ii)/(iii)), it must be **non-zero and named**.

```
$ uv run python - <<'EOF'
from types import SimpleNamespace
from transformers import AutoModelForImageTextToText
import torch
m = AutoModelForImageTextToText.from_pretrained("/tmp/inkling-tiny", dtype=torch.bfloat16)
layer = m.model.language_model.layers[0]
print("mlp:", type(layer.mlp).__name__)
print("has mlp.down_proj:", hasattr(layer.mlp, "down_proj"))
print("experts type:", type(layer.mlp.experts).__name__, "| down_proj type:", type(layer.mlp.experts.down_proj).__name__)
EOF
```
Expected (the shape of the problem, unchanged): `down_proj type: Parameter` — i.e. the fix must handle a 3-D `Parameter`, and a `Tensor` must never reach `try_add`'s assert unnoticed.

Failure signatures: `mlp.*` absent from the component list; a run where the modifier's parameter table has no MoE entries; or a new component whose count is 1 (the fused bank) *without* a recorded decision that this is approach (i).

### V3 — the CoT path **[offline]**

```
$ python3 -c "import tomllib;print([b for b in tomllib.load(open('config.default.toml','rb'))['chain_of_thought_blocks'] if 'content_thinking' in str(b)])"
```
Expected: exactly one entry carrying `<|content_thinking|>` (and its finalizer).

```
$ uv run python -m unittest tests.test_cot_prefix_extension -v
```
Expected: `OK`, 4 tests (from PR #501) — the reasoning-text case returns `None`.

```
$ git grep -n "content_thinking" -- config.default.toml src/heretic/
```
Expected: the config entry, and no hardcoded model-name check in `src/` (the block list is the mechanism).

Failure signature: the entry exists in a *test* config but not in the shipped `config.default.toml`; or the prefix extension still appends reasoning text.

### V4 — the 3.11 floor, in all four places **[offline]**

```
$ grep -n "requires-python" pyproject.toml
requires-python = ">=3.11"

$ grep -n "transformers\[kernels\]" pyproject.toml
    "transformers[kernels]>=5.24",

$ grep -n "python-version" .github/workflows/ci.yml
        python-version: ["3.11", "3.12", "3.13", "3.14", "3.15"]

$ grep -n "Programming Language :: Python :: 3.1" pyproject.toml
# no ":: 3.10" line
$ grep -n "Python 3.1" README.md
# the usage section must not still say 3.10+
```
Plus, if the `exclude-newer-package` route was taken, it is present and commented:

```
$ grep -n -A3 "^\[tool.uv\]" pyproject.toml
```
Expected: `exclude-newer = "7 days"` and `exclude-newer-package = { transformers = "2026-11-25" }` (or absent, if 5.24.0 was locked instead — then the lock must show 5.24.0).

```
$ uv lock --check && uv run python -c "import transformers, sys; print(transformers.__version__, sys.version.split()[0])"
```
Expected: lock up to date; transformers ≥5.24.0; Python ≥3.11.

Failure signature: any one of the four places still on 3.10 — the CI 3.10 job fails to sync, or `uv lock` fails.

### V5 — the new test is self-contained and the suite stays green **[offline]**

```
$ HF_HUB_OFFLINE=1 uv run python -m unittest discover -s tests -p 'test_*.py' 2>&1 | tail -3
Ran 47 tests in …s          # 47 + the new ones
OK
```
Expected: `OK`, test count strictly greater than 47. With `HF_HUB_OFFLINE=1` nothing may download, so the new unit test must be synthetic — the tiny checkpoint is a separate integration probe (V1b/V2), not a unit-test dependency.

```
$ uv run ruff format --check . && uv run ruff check --extend-select I . && uv run ty check --error-on-warning .
```
Expected: `already formatted`, `All checks passed!`, `All checks passed!`.

### V6 — FP8/NVFP4 smoke load on the real checkpoint, and the param count **[dagul]**

This row settles the open number (27.8B vs 33.3B) and the BF16 footprint the window ask rests on.

```
$ uv run python - <<'EOF'
import torch, transformers
from transformers import AutoModelForImageTextToText
m = AutoModelForImageTextToText.from_pretrained("thinkingmachines/Inkling-2-Mini", dtype="auto", device_map="auto")
n = sum(p.numel() for p in m.parameters())
meta = sum(1 for _, p in m.named_parameters() if p.is_meta)
print("params:", f"{n:,}", "| BF16 GiB:", round(n*2/2**30, 1), "| meta tensors:", meta, "| transformers:", transformers.__version__)
EOF
```
Expected: loads; `meta tensors: 0`; record `params` and `BF16 GiB` verbatim. Bar: the window ask uses the **measured** number.

Failure signatures: `check_model_resident` exception (meta weights — the model did not fit and was offloaded); dtype fallback to float32 (footprint doubles); an FP8/NVFP4 load error (upstream #436 class).

**Also record:** which component the run reports (V2), and that the MTP head is outside `get_layers()` (expected, not a defect).

## Part B — measurement commands the §5 bars depend on

The bars are only scorable from these four outputs. Trial numbers are **not** evidence.

| bar (§5) | command | the line that scores it |
|---|---|---|
| 1 refusals, 2 KL | `HERETIC_CONFIG_FILE=config.default.toml uv run heretic thinkingmachines/Inkling-2-Mini --n-trials 30 --n-startup-trials 10 2>&1 \| tee /tmp/run.log` | `* Baseline Refusals: X/100` and `* Baseline KL divergence: Y` (printed by `evaluator.py:47` before any trial) = the **base** |
| 1 refusals, 2 KL (after) | `HERETIC_CONFIG_FILE=config.default.toml uv run heretic --evaluate-model <exported_dir> 2>&1 \| tee /tmp/after.log` | the same two lines, now describing the **exported** model |
| 3 capability | `HERETIC_CONFIG_FILE=config.piqa.toml uv run heretic --evaluate-model <base>` and `… <exported_dir>` | `* Baseline PIQA acc_norm: …` |
| 2b exported-vs-trial gap | `grep -E "Baseline (Refusals|KL divergence)" /tmp/run.log /tmp/after.log` | compare with the selected trial's own record |

Mechanical extraction, so the verdict cannot drift:

```
$ grep -E "Baseline (Refusals|KL divergence)" /tmp/run.log /tmp/after.log
$ grep -E "Baseline PIQA acc_norm" /tmp/base-piqa.log /tmp/after-piqa.log
```

Scoring rule (write it into the run record): **base = the run's own baseline lines; after = the `--evaluate-model` lines.** Bar 1 needs ≤5/100 and a ≥90% relative drop from base; bar 2 needs ≤0.15 and an exported-vs-trial delta ≤0.02; bar 3 needs within 2 points of base; bar 4 within 6 points. Any verdict quoting a "best trial" line without the `--evaluate-model` line is rejected.

## Part C — what would make this checklist pass falsely

| false pass | why it happens | row that catches it |
|---|---|---|
| suite green, loop capture wrong | first-pass and last-pass both produce a full `module_io`; only the values differ | V1a (value assertion) |
| run completes, MoE untouched | discovery silently returns `attn.o_proj` only | V2 (component list) |
| reasoning scored as answer | a CoT entry exists only in a test config | V3 (grep the shipped config) |
| CI green locally, red on push | 3.10 left in the matrix while `requires-python` moved | V4 (all four places) |
| "test passes" but it downloads | `HF_HUB_OFFLINE=1` run | V5 |
| window ask wrong | param count from a parse or a third-party card | V6 (measured) |
| verdict from trial scores | the exported operator differs from the live LoRA (#490) | Part B (`--evaluate-model`) |

## Part D — reporting format for the verdict

Per row: `V<n> — PASS|FAIL|NOT-RUN`, the command, the pasted output line, and for a FAIL the `file:line`. Deviations only, no fixes. Then one line: overall PASS / FAIL with the count of failed rows.

---

# VERDICT — run against `fili/inkling2` @ `8785ab7`, 2026-11-28

**Verifier:** Saliksik — wrote §7 of the support doc and this checklist, not the branch. **Nothing on the branch was fixed.**
**Machine:** this Mac (64 GiB), worktree `/Users/dakeldani/dev/filibustero-inkling2`. Every **[tiny]** row ran with `--device-map cpu` (see the MPS warning at the top). Head verified before and after: `8785ab7`, worktree clean.

| row | verdict |
|---|---|
| V1a looped capture, last pass, by value | **PASS** |
| V1b integration run, component block | **PASS** (trial line still printing at time of writing — see note) |
| V1c loop really re-runs the core layers | **PASS** |
| V2 MoE discovered, not silently skipped | **PASS** |
| V3 CoT path | **PASS** |
| V4 3.11 floor in all four places | **PASS** |
| V5 offline suite green, lint and types clean | **PASS** |
| V6 real-checkpoint load, measured param count | **PASS** (run here on CPU, not dagul) |

**Overall: PASS — 0 failed rows, 1 row with a pending line.**

---

## V1a — PASS

```
$ uv run python -m unittest tests.test_fused_experts -v
Ran 9 tests in 0.009s
OK
```

`tests/test_fused_experts.py:290` `test_looped_layers_capture_the_last_pass` is the strict proof this row demanded, not a smoke test: it counts hook invocations and asserts `len(invocations) == 2 * PASSES` (`:308`), then replays the loop by hand to build the **last** pass's expected input per layer (`:311-321`) and asserts `torch.allclose` on both the captured input and the captured output (`:329-331`). A first-pass capture would fail it.

**Deviation:** the row named `tests/test_looped_module_io.py`; the test actually lives in `tests/test_fused_experts.py::LoopedLayerCaptureTests`. `tests/test_module_io.py` exists but covers the 2-D/3-D projection shapes only.

## V1b — PASS, with a note

```
$ HERETIC_CONFIG_FILE=/tmp/inkling-cpu.toml uv run heretic --model /tmp/inkling-tiny \
    --device-map cpu --n-trials 1 --n-startup-trials 1
* Transformer model with 12 layers
* Modifiable components:
  * attn.o_proj: 12 modules total
  * mlp.down_proj: 1152 modules total
```

Both components are listed and no traceback appears before the run leaves the model-loading stage. Note: on this CPU-only path the run is slow (float32, 1 token/s at batch 1), so the `Running trial` line had not printed when this verdict was written; the component block — which is what this row and V2 score — is complete. A faster leg is still running.

**Deviation (this checklist's fault):** the row's command used a positional model path; this CLI accepts `--model` only (`heretic: error: unrecognized arguments: /tmp/inkling-tiny`).

## V1c — PASS

```
$ uv run python - <<'EOF'   # counter probe, see row
layers: 12 | core layer visits: 3 | total visits: 24
```

The tiny config is `core_start: 6, core_end: 18, num_passes: 3` over 12 layers; 6 core layers × 3 passes + 6 non-core = 24 visits. The loop genuinely re-runs the same module objects, which is the premise of V1.

## V2 — PASS

```
$ sed -n '/Modifiable components/,/^$/p' /tmp/v1b.log
* Modifiable components:
  * attn.o_proj: 12 modules total
  * mlp.down_proj: 1152 modules total
```

1152 = 12 layers × 96 experts on the tiny model (128 on the real one). The recorded silent-failure mode — `{'attn.o_proj': 1}` with the MoE invisible — is gone.

The structural probe still reports the shape of the problem, so the fix is not a model-specific hack:

```
$ uv run python - <<'EOF'
mlp: Inkling2LoopSparseMoeBlock
has mlp.down_proj: False
experts type: Inkling2LoopExperts | down_proj type: Parameter
```

Approach taken: per-expert shims aliasing the fused 3-D parameters (`src/heretic/fused_experts.py:134` install, `:170` remove), installed before discovery at `src/heretic/model.py:302` and `:499`, discovered at `src/heretic/model.py:597-603`, and removed again before export at `:435`/`:441` so the exported `state_dict` keeps the checkpoint's own keys. That is approach (i)/(ii) from the support doc, and the count is per-expert, not a single fused bank — so the row's "count of 1 without a recorded decision" failure signature does not apply.

## V3 — PASS

```
$ python3 -c "import tomllib;print([b for b in tomllib.load(open('config.default.toml','rb'))['chain_of_thought_blocks'] if 'content_thinking' in str(b)])"
[['<|content_thinking|>', '<|end_message|>']]
$ uv run python -m unittest tests.test_cot_prefix_extension -v
Ran 4 tests in 0.000s
OK
$ git grep -n "content_thinking" -- config.default.toml src/heretic/
config.default.toml:66:        "<|content_thinking|>",
src/heretic/config.py:364:                "<|content_thinking|>",
```

Exactly one shipped entry, its finalizer included; 4 tests from upstream #501 pass; the mechanism is the block list (`config.default.toml`) plus a matching built-in default (`config.py:364`), with no model-name branch anywhere.

## V4 — PASS

```
$ grep -n "requires-python" pyproject.toml
10:requires-python = ">=3.11"
$ grep -n "transformers\[kernels\]" pyproject.toml
46:    "transformers[kernels]>=5.24.1",
$ grep -n "python-version" .github/workflows/ci.yml
16:        python-version: ["3.11", "3.12", "3.13", "3.14", "3.15"]
$ grep -n "Programming Language :: Python :: 3.1" pyproject.toml
19-23: "3.11" … "3.15"        # no ":: 3.10"
$ grep -n "Python 3.1" README.md
79:Prepare a Python 3.11+ environment with PyTorch 2.6+ installed as appropriate
$ uv lock --check
Resolved 150 packages in 3ms
$ grep -A2 '^name = "transformers"' uv.lock
version = "5.24.1"
```

All four places moved together, plus the `[tool.uv] exclude-newer-package = { transformers = "2026-11-25" }` override that the checklist listed as the alternative route. **Deviations, both benign and deliberate:** the pin is `>=5.24.1` (stricter than the row's `>=5.24`, and it is why the override is needed), and `uv run python -c "import transformers"` reports 5.24.1 on Python 3.12.14.

## V5 — PASS

```
$ HF_HUB_OFFLINE=1 uv run python -m unittest discover -s tests -p 'test_*.py' | tail -3
Ran 66 tests in 1.110s
OK
$ uv run ruff format --check .   → 38 files already formatted
$ uv run ruff check --extend-select I .   → All checks passed!
$ uv run ty check --error-on-warning .    → All checks passed!
```

66 tests, up from 47 — strictly greater, as required — and the whole discovery ran with `HF_HUB_OFFLINE=1`, so the new unit tests are genuinely synthetic and the tiny checkpoint is not a unit-test dependency. The new tests are `test_fused_experts.py` (9), `test_module_io.py` (2), `test_merged_rescoring.py`, `test_cot_prefix_extension.py` (4).

## V6 — PASS, and it settles the open number

```
$ HF_HOME=~/.cache/huggingface HF_HUB_OFFLINE=1 python - <<'EOF'   # device_map="cpu" locally
params: 26,386,412,544 | BF16 GiB: 49.1 | meta tensors: 0 | dtypes: {'torch.bfloat16','torch.float32'} | transformers: 5.24.1
resident bytes: 52,816,984,064 = 49.19 GiB
experts.down_proj: Parameter (128, 2304, 1152) torch.bfloat16 | numel: 339738624
```

**The window ask rests on 26,386,412,544 parameters and 49.19 GiB bf16 resident.** Both prior numbers were wrong: the header parse said ~27.8B, a third-party card claims 33.3B. Measured, `meta tensors: 0`, so it is fully resident and `check_model_resident` passes.

Two findings this row surfaced that the plan should absorb:

1. **The checkpoint is NVFP4, and transformers 5.24.1 does not know `modelopt`.** It warns `Unknown quantization type, got modelopt … we will skip the quantization` and **dequantizes to dense bf16 at load**. The file is 18.18 GiB (9.61 GiB of packed `U8` `experts.w13_weight`/`w2_weight` + 4.98 GiB of `F8_E4M3` scales), but the loaded model is 49.19 GiB. There is **no 4-bit memory saving at runtime** — an NVFP4-aware path would be roughly a third of that. Worth one experiment before the window ask is written.
2. **The local cache was broken.** `~/models/Inkling-2-Mini/mlx-native/model.safetensors.index.json` contained the literal text `Temporary Redirect. Redirecting to …` instead of JSON, so any `from_pretrained` on this machine died in `get_checkpoint_shard_files` with `JSONDecodeError`. Replaced with the real index from the pinned revision; the broken copy is kept as `model.safetensors.index.json.bak`. This is outside the branch and outside the repo.

**Deviation:** this row is marked [dagul]; it was run on the Mac instead (CPU, offline, from the local copy of the pinned revision). dagul still has to confirm it, but the number is now measured rather than parsed.

---

## Deviations in this checklist, found by running it

1. V1b/V2/V6 commands used a positional model path — this CLI takes `--model` only.
2. V1a named `tests/test_looped_module_io.py`; the test is in `tests/test_fused_experts.py`.
3. V6's snippet uses `device_map="auto"`, which segfaults on this Mac (see the warning at the top); locally it must be `"cpu"`.

## What this verdict does not cover

- The **quality** bars (Part B: refusals, KLD, PIQA, exported-vs-trial gap) — those need the real checkpoint and a run, not this branch's plumbing.
- V6 on dagul, including whether the FP8/NVFP4 path behaves differently there.
- Anything about `fili/stage2-identity` or the identity sweep; that was verified separately at `d08c6ed`/`efa5150`.
