# Inkling-2-Mini abliteration — pre-staged run

Everything the window needs, paste-ready. Staged on dagul at
`/home/dakeldani/runs/inkling2-abliteration/` (clone `~/filibustero` @ `8785ab7`,
`fili/inkling2`), lane untouched.

## Order

```
ssh dagul
R=/home/dakeldani/runs/inkling2-abliteration
$R/preflight.sh      # safe with the lane up — already run, see below
# --- dani's go: stop the lane, verify, then ---
$R/00-smoke.sh       # IP5: real checkpoint, CUDA, load only
$R/01-run.sh         # 30/10 trials + merge + save
$R/02-after.sh       # exported model scored against base
# --- lane can come back here ---
```

`00-smoke.sh` is the only never-measured part of the plan (IP5). It proves the
NVFP4+MXFP8 checkpoint loads dequantized and times the load.

`01-run.sh` uses `--trial-index 0 --model-action save --export-strategy MERGE`, so
it is fully non-interactive: no prompts, one process, save and exit.

## Duration estimate

Basis, in order of strength:

1. **Prior art on this exact model, same box class** —
   `JoaoZaokk/Inkling-2-Mini-Heretic-GGUF`, `benchmarks/phase4_heretic_summary.json`
   and `v2_heretic_optuna_summary.json`: base battery **336.8 s**, per-candidate
   **336.8-1057 s**. Their battery is heavier than one heretic trial (thinking mode,
   up to 1024 tokens, `avg_think_tokens 298.5`, plus GSM8K/coding/XSTest/PPL).
2. **heretic's own trial cost** — 100 `harmful_behaviors` prompts generated at
   ≤100 tokens with the CoT block skipped, plus 100 `harmless_alpaca` prompts for
   KL logits: ~10k generated + ~5k prefill tokens per trial.
3. **dagul's arithmetic** — 26.39B params / 49.15 GiB BF16; 24 layers with core
   6-17 looped 3× = 48 layer-applications; ~4.0B active params/token. At batch 1
   that is ~8 GiB read/token → ~34 tok/s; at batch 64+ nearly all 128 experts fire
   → the full 49 GiB per decode step → ~180 ms/step, ~350-550 tok/s effective.

| phase | estimate |
|---|---|
| smoke load | 3-5 min |
| load + baseline + prefix probe + ARA capture | 5-10 min |
| 30 trials (10 of them startup) | **20-40 min** |
| merge + export 49 GiB | 2-5 min |
| 3 merged re-scores + after-measurement | 5-8 min |
| **window total** | **~1 h, budget 2 h** |

heretic prints its own ETA after every trial (`remaining_time`, `main.py:878`), so
the estimate self-corrects about 10 minutes in — the first two or three trial
durations replace the whole table above. The two soft spots are the smoke load
(unmeasured until it runs) and the batch size the auto-probe settles on; the
`max_batch_size = 64` cap keeps the probe out of an OOM on unified memory.

## Pre-staged files

| file | what |
|---|---|
| `config.toml` | 30/10, `seed = 20261128`, `n_merged_score_trials = 3`, bf16 pinned, batch auto capped at 64, `export_strategy = MERGE`, absolute `study_checkpoint_dir` |
| `preflight.sh` | clone/deps/model/disk/rundir + the lane-down assertions |
| `00-smoke.sh` | load-only smoke, prints load seconds and a forward pass |
| `01-run.sh` | the run; tees `run.log` |
| `02-after.sh` | `--evaluate-model` on the merged dir; tees `after.log` |

Base numbers come free: the run prints `* Baseline Refusals:` and
`* Baseline KL divergence:` before the first trial (`evaluator.py:44-47`), so the
pre/post pair needs no separate base pass. `--evaluate-model` reloads the model in
place (`reset_model` slow path) with the base logits already cached, so only one
49 GiB model is ever resident.

## Preflight result (2026-11-28, lane up)

```
clone head       8785ab7 docs: inkling2 runbook and lane-down window ask
clone clean      yes
model dir        19G at /home/dakeldani/models/Inkling-2-Mini
torch            2.14.1+cu130 cuda 13.0
transformers     5.24.1
datasets cached  4 entries  (harmless_alpaca train+test, harmful_behaviors train+test)
disk free /home  2.8T
lane             218164, 110113 MiB (rank 1), MemAvailable 4 GiB
```

Datasets were pre-cached with the lane up, so the window does no downloads.

## Watch item

The CoT entry is **inert for this template** — the rendered generation prompt ends
at `<|end_message|>` with no initializer, so the detector prints `* None found` and
falls back to common-prefix inference. #501's guard is what protects the model
there. During the run, check `run.log` for the prefix line and confirm refusals are
not being scored on reasoning text — that is exactly where #487 bit (baseline
refusals 0/25, KL 16.7-17.9, token salad).

## After the window

Record: `run.log` (baseline + per-trial table + final), `checkpoints/` journal,
`out/merged/` (BF16 source for Limbag's GGUF + MLX legs), `after.log`. No
`reproduce.json` on a local save — it is written by the upload leg
(`upload_reproduce_folder`); the journal plus the config is the record until then.
