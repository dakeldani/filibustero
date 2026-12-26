# Mechanical runnability review — fili Inkling-2-Mini cyber post-training plan

**Reviewed:** `docs/fili-inkling-cyber-posttrain-plan.md` @ `d5b335d` (branch `fili/eval-prompts`, 576 lines).
**Reviewer:** Manunulat (W44, dani via Chief). **Method:** static only — extraction, `py_compile`, argparse surface, path existence, stub-exercised guards. No model loads, no GPU, dagul untouched (paused).
**Standard:** the ablagent plan's review, which found 16 blockers including the checkpoint-key trap.

## Verdict

**Not runnable as written; now runnable up to the live probes.** One fatal (the sibling plan's trap, same class), three blockers, three parsed-but-unconsumed flags (silent no-ops), two guard gaps, two spec gaps. All fixed mechanically in this pass. Both listings compile after re-extraction; 11/11 guard cases STOP or pass as intended. One assumption remains UNVERIFIED-LIVE and is named at the bottom.

## Findings

| # | Severity | Finding | Evidence | Status |
|---|---|---|---|---|
| F1 | **fatal** | Frozen list used **checkpoint keys**: `model.llm.layers.{1..16}.attn.wo_ud` — 0/16 match loaded modules. Transformers renames `model.llm.` → `model.language_model.` and `attn.wo_ud` → `self_attn.o_proj`; the residual writer is the wrapper's inner `.linear`. | `transformers/conversion_mapping.py` (inkling block); `src/heretic/model.py:570-582` (`get_layers`), `:138-166` (`unwrap_peft_target`) | **fixed** — `resolve_sites()` matches by suffix, unwraps, STOPs unless exactly 16 |
| F2 | **blocker** | `DEFAULT_TARGETS = ["wq","wk","wv",…]` are vendor names; loaded leaves are `q_proj`/`k_proj`/`v_proj` → PEFT "target modules not found", P3.2 dies at `get_peft_model`. | conversion mapping renames `attn.wq_du`/`wk_dv`/`wv_dv` | **fixed** — `q_proj,k_proj,v_proj,gate_proj,up_proj,down_proj`; P1.2 remains the authority |
| F3 | **blocker** | Appendix B imported `fili_cyber_lora_sft`, but P1.0 writes `fili-cyber-lora-sft.py` → ModuleNotFoundError. | plan P1.0 vs Appendix B import line | **fixed** — importlib load by filename |
| F4 | **blocker** | DPO loss was computed on Python `float`s returned under `@torch.no_grad()` → `F.logsigmoid(float)` TypeError and no gradient path; P6 could never train. | Appendix B `seq_logprob` | **fixed** — `grad=` flag; policy side keeps the graph, reference side stays `no_grad`; returns tensors |
| F5 | **blocker** | `--freeze-all-32`, `--freeze-wo-ud`, `--repair` parsed but never consumed. `--freeze-all-32` silently did nothing while the receipt could claim the "capacity alternative". | Appendix A `main()`; no read of `a.freeze_all_32`/`a.repair` | **fixed** — freeze wiring + `FROZEN_EXPERTS modules=<n>` (STOP if 0); `--repair` now STOPs as unimplemented |
| F6 | **blocker** | No guard on the target set: empty list and `o_proj` (the frozen writer) both reached PEFT. | Appendix A | **fixed** — `validate_launch()` STOPs on empty set, on any target containing `o_proj`/`wo_ud`, on `--freeze-all-32` + `--no-shims` |
| F7 | spec | §5.2 promised resumability for **both** passes; Appendix B has no `--resume`/`state.json`. | §5.2 vs Appendix B args | **fixed** — text now says pass 1 only; DPO restarts from the pass-1 adapter, recorded as a simplification |
| F8 | spec | P5.1 gave no mechanism or command for the repair. The band is not a CLI knob: `ModifierConfig` carries only `plugin`/`instance_name`; the four weights are study-trial parameters. | `src/heretic/config.py:410`; `src/heretic/modifiers/ara.py:33-36`; `src/heretic/main.py:1048,1065,1086` (`sorted_trials[trial_index]`) | **fixed** — repair = re-run the take-4 study with `--trial-index 15` against the post-trained tree, with the six parameter values asserted from the log before training |
| F9 | capacity | "Experts trainable" is half true: after the shims, expert `gate_up_proj` is a bare `nn.Parameter`, so PEFT wraps only `down_proj`. | `src/heretic/fused_experts.py:36-66` | **fixed** — §5.1 says "expert down-projections trainable"; receipts must say the same |
| F10 | minor | P1.2 probe printed leaf names only, so the "§5 targets come from this file" rule could not produce full band paths or prove the resolution. | P1.2 command | **fixed** — probe now prints `leaves` **and** `band` (layers 1 and 16 full paths) |
| F11 | minor | P1.0 said "extract verbatim" without saying where the listing ends; including the closing fence is a SyntaxError (it happened during this review). | P1.0 | **fixed** — fence rule + reference sha256 recorded |

## Verification record

**Extraction (post-fix, fence-based, no line numbers):**
- Appendix A: doc lines **291–523**, 233 lines, sha256 `2aec9083a9ee6b34083ecfe5c6598a3e6be19f1051f347b1ca22bf4b135b6aed` → `py_compile` **OK**.
- Appendix B: doc lines **533–621**, 89 lines, sha256 `375aade04234b5339169d788d6acbbaa9a34f675cd2161c2b80265bf36823363` → `py_compile` **OK**.

**Guards (stub modules; no torch, no model load) — 11/11 as intended:**
empty target set STOP · `o_proj` in targets STOP · `wo_ud` in targets STOP · `--freeze-all-32`+`--no-shims` STOP · unimplemented `--repair` STOP · good targets accepted · 16 sites resolved and unwrapped · resolution survives the `base_model.model.` prefix · missing band layer STOP · duplicate site STOP · band of 17 STOP.

**Argparse surface:** runbook flags 25 distinct; 20 resolve in the Appendix parsers, `--smoke`/`--merge` exist via the dynamic `for f in (...)` loop, `--evaluate-model`/`--trial-index` belong to the heretic CLI, `--info` is rsync. **0 unknown.**

**Paths at `d5b335d`:** `config.capability.toml` present; `ablagent/benchmarks/corpora/{CYBER-REASONING-10-v1,R1-FALSE-REFUSAL-443-v1,R1-SMOKE-50-v1}.jsonl` present; provenance at `ablagent/benchmarks/PROVENANCE.md`; `docs/fili-cyber-lora-sft.py`/`docs/fili-cyber-dpo.py` absent by design (P1.0 creates them); all cited `docs/fili-*.md` present.

**Repair flow (F8):** the four band weights + `neighbor_count` are fields of `Parameters` in `ara.py:33-36`, populated from the study trial — there is no config or CLI surface for them. `--trial-index` indexes `sorted_trials`, i.e. the Pareto front (front index 15 = `trial.number` 9; verdict doc correction `676ed99`). P5.1 now names that mechanism and the values to assert.

**Unchanged, still open:** bab had **32 G free of 916 G** on 2026-12-03 against ≈170 G needed. **Superseded 2026-12-03 17:30Z — see Addendum (compute moved to dagul).** The disk gate is P0 and the cleanup decision is dani's; no fix was attempted here.

## Deferred (deliberately not fixed)

- **DPO resumability** — not implemented; the plan now states the limitation instead of implying it. Adding it is a code change, not a mechanical fix.
- **Live module names and shim survival** — P1.2/P1.3 on bab; see below.
- **DPO pair quality, beta, epoch count** — untouched by this review.

## The one assumption that stays UNVERIFIED-LIVE

That on the real 50 GB candidate `model.language_model.layers.{1..16}.self_attn.o_proj` resolves exactly once per layer, unwraps to the inner `.linear`, and that the expert shims survive `get_peft_model` so their `down_proj` LoRA attaches (P1.2/P1.3). The static evidence is strong — conversion mapping, `get_layers()`, `unwrap_peft_target()`, `fused_experts.py` — but nothing here loaded a model, so P1.2's printed `band` list is the first real check, and it must run before P3.

## What changed in the plan

Appendix A: runtime site resolution; corrected target names; launch guards; `--freeze-all-32` wired; `--repair` STOP. Appendix B: tensor/grad-correct DPO loss; importlib load; corrected targets. Text: §5.1 frozen/target/capacity wording; §5.2 resumability scope; P1.0 fence rule + reference hashes; P1.2 probe output; P5.1 repair mechanism + assertions; Appendix A notes (1) and (6).

## Addendum — 2026-12-03 17:30Z (W48: compute moved to dagul)

dani moved this plan's compute target from bab to dagul. Everything above about the code and the tensor logic still stands; the environment legs were rewritten against measured dagul facts, not find-and-replaced:

- **Disk gate resolved.** dagul: **2.4 T free of 3.7 T**. Footprint ≈170 G (candidate 50 G in place + base 19 G + two merged snapshots 2×50 G + adapters/receipts ~20 G), ≈120 G new — P0.1 passes with ~14× headroom. No cleanup decision needed.
- **No copy step.** The candidate is already at `dagul:/home/dakeldani/runs/take4/out/merged`; P2.1 verifies it in place and P0.2 hashes it pre-run. It is the only copy.
- **Venv reused, not rebuilt.** `dagul:/home/dakeldani/filibustero/.venv` is uv-built (`uv 0.13.10`, CPython **3.12.14**, **no pip**) with torch `2.14.1+cu130`, torchvision `0.29.1+cu130`, transformers **`5.24.1`** (P0.5 corrected from 5.24.0), peft `0.21.2`, accelerate `1.15.0`, datasets `5.0.1`, optuna `5.0.0`, bitsandbytes `0.50.2`, safetensors `0.8.0`, numpy `2.5.3`, `heretic-llm 2.2.0.dev0` editable. No installs expected; Spanner is the only install path.
- **P0.3 fails closed today.** 22 GiB MemAvailable (< 80) and `dsgb10_rank --rank 1 --mode serve` up. The lane is never touched, so P0.6 and every GPU step behind it wait for dani's window. `nvidia-smi` memory queries return `[N/A]` on this box — `/proc/meminfo` is the gate.
- **Lane and exclusion rules.** dagul's serving lane is dani's and wins; ablagent and filibustero never hold dagul concurrently.
- **P0.6** is now a normal first step, not a read-only deferred one.
- The UNVERIFIED-LIVE assumption above is unchanged: module-path resolution and shim survival on the real artifact, decided by P1.2/P1.3.
