# Inkling-2-Mini abliteration — runbook and window ask

Stage 3 deliverable. Written before the run so the bars and the window are on the
record first. Everything here is measured on the boxes, not parsed from a card.

Branch `fili/inkling2`, worktree `/Users/dakeldani/dev/filibustero-inkling2`,
off `cd315cb`. Local commits only, nothing pushed.

## 1. What landed (order: #600 → IP2 → #501 → #495 → IP4)

| commit | what |
|---|---|
| `a5fb84c` | upstream #600 verbatim — 2-D MoE activation capture (fixes #598) |
| `494aa38` | transformers `>=5.24.1`, Python floor `>=3.11`, CI matrix, marker-split CUDA index |
| `3bf6f0b` | IP2 looped-layer last-pass-wins capture + IP3 fused-expert shims (`src/heretic/fused_experts.py`) + relaxed 2-D guard for routed experts |
| `235ccfd` | upstream #501 — closed CoT prefix extension |
| `8aff764` | upstream #495 — re-score top trials on the merged model (`n_merged_score_trials`) |
| `9a81a2c` | upstream lint drift under the locked ruff (`datetime.UTC`) |
| `3c20539` | IP4 — Inkling CoT block `<|content_thinking|>` / `<|end_message|>` |
| `5525702` | V1b fix — wrapped `attn.o_proj` resolved to its inner Linear (PEFT rejected the wrapper, so no trial could start) |

Checks: `Ran 73 tests` OK, `ruff check --extend-select I` + `ruff format --check`
clean, `ty check --error-on-warning` clean. Integration on the real
`tiny-random/inkling2-loop` (CPU, offline): `installed shims on 12 blocks`,
`DISCOVERY {'attn.o_proj': (1,12), 'mlp.down_proj': (96,12)}`, PEFT accepts all 1164 targets — before IP3 the MoE
was invisible and the ablation would have touched the attention only.

## 2. The one open number, measured

```
PARAMS: 26386412544        (sum(p.numel()) over all 1091 params, meta device)
BF16 GiB: 49.15
class: Inkling2LoopForConditionalGeneration
```

Saliksik's header parse said ~27.8B / ~51.8 GiB and a third-party card claimed
33.3B / ~62 GiB. The measured truth is **26.39B params / 49.15 GiB BF16**, with
**49.19 GiB resident** and meta tensors 0 confirmed independently in Saliksik's V6.

`hf_quant_config.json` declares mixed NVFP4 + MXFP8; transformers warns
`Unknown quantization type, got modelopt ... we will skip the quantization` and
**dequantizes to dense BF16 at load** — 18.18 GiB on disk becomes 49.19 GiB in
memory, so there is no 4-bit saving at runtime and the window must be sized on
BF16. (Saliksik also found and repaired a corrupt
`~/models/Inkling-2-Mini/mlx-native/model.safetensors.index.json` on this machine,
which broke every `from_pretrained`; `.bak` kept.)

## 3. Gate: can the run happen with the serving lane up? — NO

The lane is `dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8`, profile
`picom-code-pico-tp4-uncensored`, ranks 0-3 on polgas/dagul/bab/tomas, ~77.7 GB
per rank.

```
dagul: MemTotal 129168492 kB, MemAvailable 5077508 kB   (~4.8 GiB free)
dagul: nvidia-smi compute app  -> pid 218164, 110113 MiB (107.5 GiB)
bab:   MemAvailable ~4-5 GiB;  pid 258759 dsgb10_rank --rank 2 --mode serve, 110113 MiB
```

4.8 GiB free against 49.15 GiB needed. Three reasons option C (co-exist) fails:

1. `max_memory` CPU offload buys nothing — GB10 is unified memory, so CPU-placed
   layers draw from the same pool.
2. On dagul with the lane up, **not even a CUDA context can be created**:
   `torch.cuda.mem_get_info()` -> `AcceleratorError: CUDA error: out of memory`,
   driver log `Returning 2 (CUDA_ERROR_OUT_OF_MEMORY) from cuDevicePrimaryCtxRetain`.
3. The lane already holds 107.5 GiB of 121 GiB.

**Verdict: a lane-down window is required.** Lane down frees 107.5 GiB, so a plain
BF16 load (49.15 GiB) fits with margin even before any offload.

## 4. The window: stop, verify, start

Preferred (tofu):

```
tofu stop
tofu start picom-code-pico-tp4-uncensored
```

Raw fallback, on polgas:

```
cd ~/.runners/pico-dgx-ds4/ds41f-4xgx10-switchless
export FLEET=.../fleet-uncensored.conf
DSGB10_ADDR="127.0.0.1 192.168.50.210" DSGB10_PORT=9000 engine/server/service.sh stop
docker stop dsgx10-vision
```

Rank 0 stops ranks 1-3. `service.sh status` exits 3 when not running.

Verify before starting the run:

```
pgrep -af dsgb10_rank          # no rank processes
nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # 0 procs on all four
free -g                        # dagul MemAvailable back to ~110 GiB
```

Never touch the lane without dani's explicit go — "the lane looks idle" is not go.

## 5. Run plan

Model on dagul: `/home/dakeldani/models/Inkling-2-Mini` (20.2 GB, 13 entries,
copied bab -> dagul at 277 MB/s).

```
cd /home/dakeldani/filibustero && $HOME/.local/bin/uv run heretic \
  /home/dakeldani/models/Inkling-2-Mini \
  --model-device cuda --dtypes bfloat16 \
  --n-trials 30 --n-startup-trials 10 --n-merged-score-trials 3 \
  --seed <fixed> --save-directory <run-dir> \
  --collect-reproducibles <run-dir>/reproduce.json
```

- `uv` on dagul is not on the non-interactive PATH; use `$HOME/.local/bin/uv`.
- transformers 5.24.0 lacks `inkling2_loop`; 5.24.1 is the floor and is pinned.
- The run writes a `reproduce.json` (Grimoire flow) — keep it, it is the record.
- Reproducibility hashes for the existing test models drift because #501 and IP4
  change scoring behaviour; refresh per `tests/README.md` before the assembly pass.

## 6. Pre-registered bars

Saliksik's `docs/fili-inkling-support.md` §5 (@e276274), used as written — 30/10
first pass. Refusal rate before/after on a fixed probe set, KL delta recorded,
capability retention against `docs/quant-lab/fidelity-gate-spec.md` in
`polgas.local`.

Failure (any one voids the run): crash on the looped assert; refusals >20/100;
KL >0.5; any capability metric >5 points below base; exported refusals >5/100
worse than the selected trial; or a silent `attn.o_proj`-only ablation.

The honest result if capability breaks the bar is **FAIL**, and the record says so.

## 7. Open, deliberately not blocking

- **IP5** — the published checkpoint is quantized (NVFP4+MXFP8). Smoke-load the
  tiny checkpoint first (unquantized) to prove the path; the real load happens in
  the window. Upstream #436/#182 are the FP8 weak spots to watch.
- **IP6** — the MTP head sits outside `get_layers()`, so abliteration leaves it
  untouched. One line in the run record.
- #522, #533/#453 wait.
