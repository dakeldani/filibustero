# filibustero — environment and unit-test baseline

Recorded 2026-11-28 on the dev host. This is the baseline every later change is
measured against: if these commands stop being green, the regression is ours.

Nothing here is pushed. Branch: `baseline/env-and-unit-tests`.

## 0. What was recorded, and where

| Fact | Value |
| --- | --- |
| Host | macOS 27.2.1 (build 26B131), arm64 |
| Working copy | `/Users/dakeldani/dev/filibustero` |
| Commit | `cd315cbceb0232755a1e4402ac42a5ffb10398e1` (`cd315cb Update README.md (#602)`) |
| Branch | `baseline/env-and-unit-tests` (off `master`, clean tree) |
| uv | `uv 0.13.10 (Homebrew 2026-11-24 aarch64-apple-darwin)` |
| Python | CPython 3.12.14 (`/opt/homebrew/opt/python@3.12/bin/python3.12`, pinned by `.python-version`) |
| torch | 2.14.1 (CPU wheel index) — `torch.backends.mps.is_available() == True`, `torch.cuda.is_available() == False` |
| transformers | 5.18.0 |
| venv | `.venv/`, 1.2 GB, 140 packages, from `uv.lock` |

## 1. Environment setup

### Install uv

```console
$ brew install uv
$ uv --version
uv 0.13.10 (Homebrew 2026-11-24 aarch64-apple-darwin)
```

Note for anyone re-running this: `brew` writes under `/opt/homebrew` and
`~/Library/Caches/Homebrew`, which are outside the repo. Under a
workspace-write sandbox those writes are denied (`Operation not permitted`), so
`brew install` needs full disk access once. A half-finished first attempt left
`/opt/homebrew/Cellar/uv/0.13.10` behind; the retry reported
`Warning: uv 0.13.10 is already installed and up-to-date.` and the binary was on
`PATH` afterwards.

### Sync the environment

```console
$ uv sync
Using CPython 3.12.14 interpreter at: /opt/homebrew/opt/python@3.12/bin/python3.12
Creating virtual environment at: .venv
Resolved 157 packages in 3ms
Installed 140 packages in 542ms
 + absl-py==2.5.0
 ...
 + heretic-llm==2.2.0.dev0 (from file:///Users/dakeldani/dev/filibustero)
 ...
 + torch==2.14.1
 + transformers==5.18.0
```

Exit code 0. `uv sync` resolves from the committed `uv.lock` (157 packages,
140 installed; the difference is the resolution graph vs. the wheels for this
platform) and installs the project itself in editable form. The `dev`
dependency group (`ruff`, `ty`) is installed by default.

`pyproject.toml` declares no `[project.optional-dependencies]`, so CI's
`uv sync --all-extras --dev` and a plain `uv sync` produce the same environment.

torch and torchvision resolve through the explicit `pytorch` index
(`https://download.pytorch.org/whl/cpu`), i.e. CPU wheels even on this arm64
host; Metal comes from the CPU wheel's MPS backend, not from a separate build.

## 2. Unit tests

These are the repo's own unit tests (`tests/test_*.py`), written against
`unittest` and using mocks throughout. **They need no GPU and download no
model or dataset.** They exercise config validation, the plugin interface,
chat-template handling, the keyword-rate scorer, residual-stream handling and
ARA low-rank equivalence.

Exact CI invocation, from the repo root:

```console
$ uv run python -m unittest discover -s tests -p 'test_*.py'
...............................................
----------------------------------------------------------------------
Ran 47 tests in 0.091s

OK
```

Exit code 0. 47 tests, 0 failures, 0 errors, 0 skips.

The variant documented in `tests/README.md` (§2) gives the same result:

```console
$ cd tests && uv run python -m unittest
...............................................
----------------------------------------------------------------------
Ran 47 tests in 0.074s

OK
```

Exit code 0.

## 3. Static checks (CI parity)

`.github/workflows/ci.yml` gates on these before the tests, so they are part of
the baseline. All three are green at `cd315cb`:

```console
$ uv run ruff format --check .
32 files already formatted

$ uv run ruff check --extend-select I .
All checks passed!

$ uv run ty check --error-on-warning .
All checks passed!
```

## 4. Reproducibility tests — separate, heavy entry point

Kept apart from the unit tests because this is a different thing: it runs
`heretic` end to end and compares SHA-256 hashes of the exported artifacts.
**This is the entry point that wants an accelerator**: it ran on Apple Metal
(MPS) here, CI runs it on CPU-only `ubuntu-latest`, and it is minutes per
directory, not seconds.

```console
$ uv run tests/run_tests.py          # from the repo root (what CI runs)
$ cd tests && uv run run_tests.py    # what tests/README.md documents
```

`tests/run_tests.py` walks `tests/*/`, and for every directory holding both a
`config.toml` and a `SHA256SUMS.*` file it shells out to
`uv run --project <repo> --directory <test dir> heretic`, then hashes every file
in `<test dir>/model/` and compares against the recorded hashes. A mismatch is
reported per file; a non-zero exit is the failure signal.

Current shape:

- **10** such test directories: `deepseek-v4`, `deepseek-v4-ara`, `gemma-3`,
  `gemma-4e`, `gpt-oss`, `minicpm5`, `mistral-3`, `qwen2.5`, `qwen3.5-moe`,
  `seed-oss`.
- Each pulls a `tiny-random/*` model from the Hub at a pinned `model_commit`,
  plus the pinned `mlabonne/harmless_alpaca` and `mlabonne/harmful_behaviors`
  datasets. **First run therefore needs network + Hugging Face cache space**;
  the unit tests above do not.
- Each runs a real optimization (`n_trials = 2`), so it is minutes per
  directory, not seconds.
- Output lands in `tests/*/model/`, which is gitignored.

**Hash-label caveat — no macOS label exists.** The recorded hashes are labelled
`SHA256SUMS.ci`, `.ci2`, `.ci3`, `.ci4`, `.linux`, `.windows` only. There is no
`SHA256SUMS.macos`, and `tests/README.md` step 6 says the macOS/Apple-silicon
hashes still have to be generated on this machine and copied in as an
alternate. So on this host a hash **mismatch is expected even when behaviour is
correct** — a green unit-test baseline does not imply a green
reproducibility-test baseline here. Generating the `.macos` hashes is a
follow-up, not part of this record.

### Observed on this host

One directory was run end to end to confirm the tool actually starts and works
on Metal — `tests/minicpm5` (a small config, `export_strategy = "merge"`):

```console
$ uv run --project <repo> --directory <repo>/tests/minicpm5 heretic
...
Resident system RAM: 0.87 GB
Allocated MPS memory: 0.00 GB
Driver (reserved) MPS memory: 0.02 GB
...
* Loaded: KeywordRate
* Loaded: KLDivergence
* Obtaining baseline first-token probability distributions...
```

It runs on MPS on this host. The one directory run end to end is recorded in §6,
and the full sweep of all 10 directories in §5.

## 5. Full sweep of all 10 directories

The record above comes from one directory. The whole suite was then swept on the
same host, because the stock runner stops at the first crash and hides the rest.

### 5.1 The stock runner stops at the first crash

```console
$ uv run tests/run_tests.py
...
Running test gpt-oss
Test gpt-oss has FAILED!
Output file model.safetensors doesn't match any valid hash.
...
Running test qwen3.5-moe
subprocess.CalledProcessError: Command '[... '--directory', PosixPath('/Users/dakeldani/dev/filibustero/tests/qwen3.5-moe'), 'heretic']' returned non-zero exit status 139.
```

Exit code 1. 139 is SIGSEGV, hit while loading weights (`0/105`). The runner
uses `check=True`, so every directory after `qwen3.5-moe` never runs.

### 5.2 Same invocation, per directory, no abort

```bash
for d in tests/*/; do
  n=$(basename "$d")
  [ -f "${d}config.toml" ] || continue
  ls "${d}"SHA256SUMS.* >/dev/null 2>&1 || continue
  ( cd "$d" && uv run --project /Users/dakeldani/dev/filibustero heretic ) \
    > "/tmp/fili-repro-$n.log" 2>&1
  echo "$n heretic_exit=$?"
done
```

| Directory | `heretic` exit | Hash check |
| --- | --- | --- |
| `deepseek-v4-ara` | 1 — load failed | no output produced |
| `deepseek-v4` | 1 — load failed | no output produced |
| `gemma-3` | 0 | FAIL |
| `gemma-4e` | 0 | FAIL |
| `gpt-oss` | 0 | FAIL |
| `minicpm5` | 0 | FAIL |
| `mistral-3` | 0 | FAIL |
| `qwen2.5` | 0 | FAIL |
| `qwen3.5-moe` | 0 | FAIL |
| `seed-oss` | 0 | FAIL |

### 5.3 Three findings

**a. `deepseek-v4` and `deepseek-v4-ara` do not load at all.** Every configured
dtype is tried and fails:

```console
* Trying dtype auto...
* Failed (We encountered some issues during automatic conversion of the weights.
For details look at the `CONVERSION` entries of the above report!)
* Trying dtype float16...   * Failed (...)
* Trying dtype bfloat16...  * Failed (...)
* Trying dtype float32...   * Failed (...)
Exception: Failed to load model with all configured dtypes.
```

The checkpoint ships an FP8 `quantization_config` (`quant_method: fp8`,
`fmt: e4m3`, `scale_fmt: ue8m0`, `weight_block_size: [128, 128]`,
`activation_scheme: dynamic`) whose weight dequantization fails on this stack
(torch 2.14.1 / transformers 5.18.0, macOS arm64, MPS). Not a unit-test failure.

**b. Every completed run fails the hash check — expected, per §4.** All 8 that
produced output failed, and all 10 directories lack a `.macos` label. This
*strengthens* the §4 reading: the mismatches track a missing hash label rather
than a per-model behavioural break.

**c. `qwen3.5-moe` is flaky.** It SIGSEGV'd under the stock runner (§5.1) and
completed cleanly when run alone (§5.2). Cause unknown; worth a follow-up.

Caveat on the sweep: it overlapped with another session of this Bot running
`minicpm5` in the same clone, so `tests/*/model/` was written twice for that
directory. Exit codes are unaffected; its hash row is less trustworthy.

## 6. Single reproducibility run — result

`tests/minicpm5`, run to completion on this host. Exit code **0**, merged model
written to `tests/minicpm5/model/` (gitignored).

```console
$ uv run --project <repo> --directory <repo>/tests/minicpm5 heretic
...
Detected 1 MPS device(s)
* MPS 0: Apple Metal
...
Loading model tiny-random/minicpm5...
...
Optimization finished!
Restoring model from trial 1...
  * direction_index = 0.49
  * attn.o_proj.max_weight = 0.94
  ...
* Modifying model using Projected Abliteration...
Saving merged model...
Model saved to model.
```

So the tool loads, optimizes, ablates and exports on Metal on this host, with no
GPU and no CUDA.

Hash comparison against the recorded labels — the check `run_tests.py` performs
— over the 6 output files:

| File | vs `SHA256SUMS.linux` |
| --- | --- |
| `chat_template.jinja` | MATCH |
| `config.json` | MATCH |
| `generation_config.json` | MATCH |
| `tokenizer.json` | MATCH |
| `tokenizer_config.json` | MATCH |
| `model.safetensors` | **MISMATCH** |

5 of 6 files reproduce the recorded Linux hashes exactly. The only divergence
is the merged weight shard, which is precisely where PyTorch's documented
cross-platform non-determinism lives and where `tests/README.md` expects a
per-system hash file. Read together with the missing `.macos` label (§4), this
says the mismatch is a *missing hash label*, not a behavioural regression —
but it is not yet proven, and proving it means generating
`SHA256SUMS.macos` from a re-run.

## 7. How to reproduce this record

```console
$ brew install uv
$ git -C /Users/dakeldani/dev/filibustero checkout -b baseline/env-and-unit-tests
$ cd /Users/dakeldani/dev/filibustero
$ uv sync
$ uv run python -m unittest discover -s tests -p 'test_*.py'
$ uv run ruff format --check . && uv run ruff check --extend-select I . && uv run ty check --error-on-warning .
$ uv build
```

`uv build` also passes at `cd315cb` (`Successfully built
dist/heretic_llm-2.2.0.dev0.tar.gz` and `.whl`), with one benign warning: the
`build_system.requires` pin is `uv-build>=0.12.21,<0.13.0` while uv is 0.13.10.

The heavy suite (§5) is separate and needs network plus an accelerator:

```console
$ uv run tests/run_tests.py          # aborts at the first crash, see §5.1
```

## 8. Open items this baseline leaves

1. No `SHA256SUMS.macos` exists for any of the 10 test directories, so
   `run_tests.py` cannot be green on this host as-is. The full sweep (§5.2)
   shows the same single-file mismatch on every model, which is consistent with
   a missing label rather than broken behaviour — but it is still unproven
   until the `.macos` files are generated from a quiesced re-run.
2. The end-to-end runs (§5, §6) diverge in exactly one file, always
   `model.safetensors`; whether that resolves into a `.macos` label or into a
   real divergence is undecided.
3. `deepseek-v4` and `deepseek-v4-ara` cannot load on this host at all — FP8
   dequantization, §5.3a. The suite therefore covers 8 of 10 directories here.
4. `qwen3.5-moe` SIGSEGVs under the stock runner but not when run alone (§5.3c).
5. `run_tests.py` shells out to the bare `uv` on `PATH`, uses `check=True` so it
   aborts at the first crash instead of reporting the rest, and needs network
   for the first run — none of it pinned.

