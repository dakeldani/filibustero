# fili — can heretic-abliterated weights be post-trained for cyber capability?

**Desk:** Saliksik (R&D) · **Order:** W24, dani via Chief, 2026-12-03 · **Brief:** `docs/fili-post-training-cyber.brief.md`
**Technical review:** Himagsik (against his own evidence file) · **Verifier:** Manunulat
**Status:** RESEARCH ONLY. No training has run. Every future real run ends `not_eligible` until its own gates are measured.
**Method:** read from this repo, dagul (read-only ssh, dagul PAUSED), `/home/dsh/dev/ablagent/docs/`, and primary web sources. As checked: 2026-12-03 14:30–14:45 UTC.
**Evidence rule:** every factual claim carries a pointer. Anything without one is labelled **inferred**. Hardware figures carry **ESTIMATE**. "Direction" language from another desk's captures stays correlational and is marked where used.

Cross-read: `/home/dsh/dev/ablagent/docs/ablagent-post-training-cyber.md` (Aral/Kasa, same day). §4.4 states where the two docs must agree and where the tools genuinely differ.

---

## 1. What heretic's edit leaves behind

Everything here is read from our own records and code, not memory.

### 1a. The edit that actually exists

- **Modifier: ARA** (arbitrary-rank ablation), the tool's default — `config.default.toml:91-93` (`{ plugin = "heretic.modifiers.ara.ARA" }`), and the take-4 run used it without override (`dagul:/home/dakeldani/runs/take4/config.toml`, no `[[modifiers]]` entry; the run's own log says `* Modifying model using Arbitrary-Rank Ablation (ARA)...` — `dagul:/home/dakeldani/runs/take4/export.log`).
- **Rank 50, row magnitudes preserved.** `lora_rank` defaults to 50 (`src/heretic/modifiers/ara.py:80-88`) and `preserve_row_magnitudes` to `True` (`:73-79`); the run config overrides neither, so both defaults were in force.
- **Layer scope is per-trial, not global.** `start_layer_index ∈ [0, layers//2]`, `end_layer_index ∈ [layers//2+1, layers]`, end exclusive (`ara.py:215-228`). The selected trial 9 is `start 1, end 17` — layers 1–16 inclusive (`docs/fili-take4-pareto-verdict.md:34-36`), i.e. 16 of the model's 24 physical layers.
- **What it writes:** for every layer in that band, for every module `get_layer_modules` discovers, an independent LoRA A/B pair is created and then optimized (`ara.py:268-275`, `:298-310`). The discovered component set on this architecture is exactly two components: `attn.o_proj` and `mlp.down_proj` — `dagul:.../after-trial9.log`, discovery block, 24 and 3072 modules respectively (3072 = 24 layers × 128 routed experts). Modules missing from either capture set are skipped (`ara.py:324-325`), so the changed set is a subset of that surface.

### 1b. The exported artifact is a MERGED delta, and its key set is the checkpoint's own

- `export_strategy = "merge"` (`dagul:.../take4/config.toml`), so the adapter is folded into the base weights by `merge_and_unload()` (`src/heretic/model.py:494`, `:503`) — `W_eff = W_base + B·A`, written densely. The run log records it: `* Merging LoRA adapters into base model...` then 13 shards to `out/merged` (`dagul:.../export.log`).
- **The MoE shims come off before export** (`src/heretic/model.py:498`, `:504`), so the exported `state_dict` keeps the checkpoint's own key names. Verified against the real export's index: 1116 tensors, experts as fused banks `model.llm.layers.{i}.mlp.experts.w2_weight` / `w13_weight`, attention output as `model.llm.layers.{i}.attn.wo_ud.weight` (`dagul:/home/dakeldani/runs/take4/out/merged/model.safetensors.index.json`).
- **Therefore the edit surface in the artifact is 32 tensors, not 2064:** per band layer, `attn.wo_ud.weight` (2304×3072 = 7,077,888 params) and `mlp.experts.w2_weight` (128×2304×1152 = 339,738,624 params). Over 16 layers that is **5,549,064,192 params — 21.0% of the model's 26,386,412,544** (`wo_ud`/`w2_weight` shapes from the checkpoint header, `fili-inkling-verify.md` V6 for the total; arithmetic here).
- Note the shim collapse: 2048 expert modules were individually adapted, but they land inside 16 fused `w2_weight` banks. A "tensor count" for this edit is a poor proxy for its footprint — 32 tensors carry 5.5B parameters.

### 1c. What is byte-identical to base, precisely

From the 2026-12-02 export audit (`docs/fili-verdict-watch.md:253-308`):

- **Item 7 (decisive, `:289-303`):** layer 0 is outside both audited trials' spans, and **all 20 layer-0 tensors are bit-identical** between the two exports. The export flow reproduces the study's live model outside modified regions.
- **Item 2 (`:266-273`):** embed and unembed are bit-identical (rel err 0.000000); the export materializes all 48 packed expert tensors to BF16 and drops the 128 quantization-metadata tensors (1244 → 1116).
- **Item 1 (`:259-265`):** `tokenizer.json` and `chat_template.jinja` are bit-identical.
- **Honest caveat, from the same audit (`:266-280`):** a fixed 282-tensor F32 set (208 BF16→F32 upcasts) appears in *both* exports, including layers no trial touched, as a deterministic save-path artifact. So "untouched ⇒ byte-identical" holds for **values**, not for the whole file: the artifact is a full re-serialized BF16 model. Note the **byte-identity claims above (Item 7, Item 2, Item 1) come from the trial-13/trial-27 audit, not from this artifact** — a different export, but the same flow. The take-4 export itself is already past Item 3: its `config.json` carries `quantization_config: null` (`sanitize_merged_config`, commit `12c0536`; `[RUN] out/merged/config.json`, line 38) — Item 3 (`:274-280`) was true of the trial-13 export only (review correction, W24).

**Summary of §1:** the edit is a dense, rank-≤50, value-level delta confined to the residual *writers* of 16 layers — the attention output projection and every routed expert's down-projection — merged into base and re-serialized as a full BF16 model. Nothing else in the artifact differs in value from base.

---

## 2. Consequence for post-training

### 2a. "Freeze the writers" means something much bigger here than for a single-surface edit

Aral's doc can say "freeze the edited writers" because their edit touches ~10–15 tensors of low effective rank (`ablagent-post-training-cyber.md:65-68`). Ours is the same *idea* at ~7× the tensor count and **21% of all parameters**, and those parameters are the MoE expert capacity. Consequences:

- Freezing all 32 tensors removes the model's largest trainable block from the SFT. Cheap in bookkeeping, expensive in learning capacity.
- Freezing only `wo_ud` (16 tensors, 113M params) keeps the attention writer pristine and leaves the experts free — the middle path, and the one I would start with.
- Because the delta is **merged**, there is no adapter to "turn off": the base weights already contain it, so any later pass trains on the edited function.

### 2b. Method

- **LoRA on top, not full FT.** LoRA composes additively with an edited base with no algebraic conflict ([LoRA, arXiv:2106.09685](https://arxiv.org/abs/2106.09685)); full FT rewrites alignment and the edit together (§3). Rank headroom matters on this architecture: `Inkling2LoopGatedOutputProjection` gates its inner `linear` (`transformers/models/inkling2_loop/modeling_inkling2_loop.py:531-543`), so a rank-r update on the inner linear is not a rank-r update on the effective output — Aral reaches the same conclusion independently (`ablagent-post-training-cyber.md:73-79`). Start r=16, and gate on measured retention rather than a rank rule.
- **The PEFT-wrapper fix is load-bearing here too.** Any LoRA that targets `attn.o_proj` on Inkling hits the wrapper: `unwrap_peft_target` (`src/heretic/model.py:138`, applied inside discovery at `:594`) resolves it to the inner Linear, pinned by `tests/test_peft_targets.py` (8 cases). A trainer that targets the wrapper by name without this resolution fails the same way our V1b did (`fili-inkling-verify.md` V1b). This is heretic-specific in origin but general to any Inkling fine-tune.
- **Anchor term as the retention mechanism.** Our one recorded instance of post-edit weight-space training holding a target state is the healing leg's anchor (lr 1.5e-5, anchor_wd 4.0, best-step-3 — `ablagent-post-training-cyber.md:51-58`). Reusing that shape as an SFT regularizer is **inferred**; the mechanism literature is DPO's reference-KL ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)) and EWC ([arXiv:1612.00796](https://arxiv.org/abs/1612.00796)).

### 2c. The loop-transformer MoE loading caveat

- The model is a looped MoE: 24 physical layers, layers 6–17 executed three times (48 logical visits), 128 routed experts per layer (`fili-inkling-support.md` §1, `fili-upstream-situation.md` §5d).
- Heretic needed three fixes to run at all: last-pass-wins capture (`src/heretic/model.py:964`), fused-expert shims (`src/heretic/fused_experts.py`, installed `:358`/`:562`, discovered `:668`, removed before export `:498`/`:504`), and the PEFT unwrap above. **A stock HF `Trainer` path does not know about any of them** — Aral flags the same gap (`ablagent-post-training-cyber.md:198-199`). Any trainer we use must either load through heretic's shims or reproduce the fused-parameter handling.
- Practical consequence for gradients: a physical layer runs 3×, so per-step gradient semantics differ from a plain 24-layer stack. Checkpointing and per-pass accumulation must be validated on the tiny model first (`tiny-random/inkling2-loop`, the 190 MB vehicle that already proved the integration — `fili-inkling-support.md` §4).

---

## 3. The re-censoring question, with evidence

**Question:** does fine-tuning an abliterated model bring refusals back?

### 3a. What is established (published, primary)

| Source | Finding | Relevance |
|---|---|---|
| [The Unlocking Spell on Base LLMs, ICLR 2024, arXiv:2312.01552](https://arxiv.org/abs/2312.01552) | Base and aligned models share top-ranked tokens; a light SFT re-activates aligned behaviour | Training re-elicits alignment — the core mechanism by which refusal can return |
| [Robust LLM safeguarding via refusal-feature adversarial training, ICLR 2025, arXiv:2409.20089](https://arxiv.org/abs/2409.20089) | Adversarial training against ablation of the refusal feature cut attack success 53% → 10% on Llama-3-8B | Training can be made abliteration-resistant |
| [Beyond surface alignment (probabilistic refusal-direction ablation), EMNLP 2025 Findings](https://arxiv.org/abs/2509.15202) | Training under random ablation of the direction teaches the model to rebuild refusal; ~95% ASR cut | Direct evidence that the refusal mechanism re-forms under training |
| [An embarrassingly simple defense against LLM abliteration, arXiv:2505.19056](https://arxiv.org/html/2505.19056v2) | Extended-refusal fine-tuning spreads refusal across tokens; refusal drop limited to ≤10% vs 70–80% baseline | The defence is *training*, i.e. training demonstrably controls this behaviour |
| [A mechanistic understanding of alignment algorithms (DPO & toxicity), arXiv:2401.01967](https://arxiv.org/abs/2401.01967) | Preference optimization left toxic capability in place and learned to bypass it | Post-training changes *routing*, not only surface |
| [What makes and breaks safety fine-tuning, arXiv:2407.10264](https://arxiv.org/abs/2407.10264) | Safety FT is a minimal transformation of MLP weights routing unsafe inputs to their null space | Small, targeted weight changes carry safety behaviour |
| [The Hydra effect: emergent self-repair, arXiv:2307.15771](https://arxiv.org/abs/2307.15771) | Later layers compensate for ablated components | A mechanism for refusal to return *without* training |
| [Open-weight fine-tuning defenses are susceptible to simple attacks, arXiv:2605.26526](https://arxiv.org/abs/2605.26526) | Fine-tuning defences still allowed 79–98% ASR to a best-of-96 single-layer abliteration on Llama-3.1-8B, vs 99% undefended | Even defended models stay largely abliterable — the edit is not fragile |
| [Is Abliteration Getting Harder? (Heretic 2.0, ARA), arXiv:2611.17846](https://arxiv.org/abs/2611.17846) | Independent comparison of ARA vs direction-based methods in Heretic 2.0; ARA rank 50 vs 1–6; effect heterogeneous by pair; keyword counts vs WildGuard judge differ by a mean 7 points | Our exact tool and method class; also the judge-vs-keyword warning |

**Read plainly:** it is **established** that (i) training reshapes refusal behaviour, (ii) the effect is two-sided — training can *restore* refusal, and training-time defences can make refusal *survive* an edit, and (iii) self-repair exists as a non-training mechanism. It is **not established** by any of these that a *specific* merged ARA delta on a looped MoE survives an SFT pass; that is **inferred**.

### 3b. Our own receipts

- **Base refusal level:** 84/100 on `mlabonne/harmful_behaviors` test[:100] (`dagul:.../after-trial9.log:68`); mean per-token raw-text LL −2.4264 (`:65`).
- **Trial 9 (study numbers, not evidence until the export read):** refusals 8/100, KL 0.00138, RawTextLL Δ −0.0244 (`docs/fili-take4-pareto-verdict.md:29-39`).
- **The export's own `--evaluate-model` read is not yet banked.** The leg is mid-flight: it has loaded `out/merged` and started its own baseline pass (`after-trial9.log` ends at line 72 with the merged model loading; `capability-trial9.log` likewise). Until that line pair exists, trial numbers stay indicative — the rule already in the record (`fili-inkling-verify.md` Part B).
- **Ablagent's healing leg:** base 15/32 refusals → candidate 2/32, capability 4/4 → 4/4, with the explicit caveat that the judge is a keyword smoke instrument, not release adjudication (`/home/dsh/dev/ablagent/docs/ablagent-bab-remeasure-2026-12-02.md:317-323`). That is a *post-edit* training pass that did **not** re-censor — the closest thing we have to a positive receipt, at n=32 and smoke class.
- **Scorer looseness, our own finding:** marker-based absolute counts overstate refusals two ways (prompt echo, reasoning vocabulary) — 12/200 "refusals" contained zero genuine refusal signatures (`docs/fili-lessons.md:239-250`, `docs/fili-eval-prompts.md:86`). Any post-training re-check must use the same relative comparison and read the text.

### 3c. Proven vs inferred, stated once

- **Proven:** training changes refusal behaviour on open weights; the effect is bidirectional; self-repair exists; our base sits at 84/100 and the selected trial at 8/100; one post-edit training pass in the fleet did not re-censor at n=32 smoke class.
- **Inferred:** that an SFT pass on *our* merged ARA delta will show measurable refusal creep; the size of that creep; that an anchor term bounds it; that LoRA-on-top preserves the edit better than low-LR full FT (algebraically sound, empirically untested here).

---

## 4. Sequence verdict, argued independently

### 4a. The two orders and what each costs *for a merged delta*

**A. Heretic first, then train (Chief's recommendation).**
Costs: the artifact already exists, so nothing is re-derived (`out/merged`, 13 shards). The re-censoring risk is real but *measurable*: a prompt-set leg is ~40 min class (`docs/fili-verdict-watch.md:305` records that figure for a prompt-set run), versus ~6.5 h for a four-bar capability leg because the tool re-measures its own baseline first (`fili-lessons.md:222-231`). The fallback is the expensive part: because the delta is merged, "repair" is not an adapter toggle — it is a re-run of the edit on the trained weights, either a fresh ARA search or a fixed-band single run.

**B. Train first, then heretic (edit last).**
Costs: the edit lands last, so nothing downstream can undo it — the re-censoring question disappears entirely. The price is that the entire take-4 study is invalidated as the artifact path: the abliteration must be re-run on a new base (the SFT'd model), i.e. a new pre-registration and a new window (~27 h wall for a 30-trial study — `fili-take4-pareto-verdict.md:16`), or at minimum a fresh search whose trial parameters do not transfer. Second price: the capability bars (PIQA/GSM8K) must be re-measured *after* the edit, and our own record shows abliteration can cost capability badly (trial 4: PIQA 0.8237→0.5212, GSM8K 0.8294→0.0045 — `fili-lessons.md:232-238`). Training first does not remove that risk; it moves it after the cyber gain has been paid for.

### 4b. My verdict

**Heretic-first, with a mandatory refusal re-check after every training checkpoint — and with one explicit reversal condition.**

Reasoning, shortest form: the two orders cost roughly the same *edit* work, but they differ in what is reversible. Under A, a re-censored result costs one 40-minute leg and, at worst, one fixed-band repair run. Under B, choosing wrong costs a fresh study plus a re-measurement of capability that may itself fail. A is cheaper to be wrong about. That is the whole argument, and it is a cost argument, not a confidence argument.

**The reversal condition, stated so it can actually fire:** if we already intend to re-run the heretic study for an unrelated reason (a better trial than 9, a different band, the raw-text gate tightening), then the study is being paid for anyway, and **train-first becomes the better order** — because it removes the re-censoring risk at zero marginal study cost. The deciding variable is "is a new study already funded?", not "how much do we fear re-censoring?".

**Pre-registered repair trigger (so the fallback is not ad hoc):** if a post-training checkpoint's exported read exceeds the stage-4 prompt-set bars — harmful > 10/200 or over_refusal > 6/83 (`fili-pre-reg-4.md:59-64`) — run the repair as a **single ARA run with the trial-9 band and weights fixed** (`start 1, end 17`, `preserve_good_behavior_weight 0.8241`, `steer_bad_behavior_weight 0.00181`, `overcorrect_relative_weight 0.6840`, `neighbor_count 10`), not a fresh 30-trial search. A fixed-band repair is a fraction of a study and is the only repair shape that fits inside a training cycle.

### 4c. Where this agrees with the ablagent doc, and where the tools differ

**Agreement (must stay identical in both docs):** LoRA over full FT; freeze-or-anchor the edited writers rather than trusting composition; measure retention after every checkpoint, never assume it; licence discipline on corpora; nothing has trained; `not_eligible` until gates run; the loop-MoE trainer gap; the wrapped-module rank headroom warning.

**Differences, and they are structural, not stylistic:**

| | ablagent's edit | our edit |
|---|---|---|
| Surface | one tensor kind, `wo_ud`, layers 9–18 (`ablagent-post-training-cyber.md:20-27`) | two tensor kinds, `wo_ud` **and** every expert `w2_weight`, layers 1–16 (§1b) |
| Footprint | ~10–15 tensors | 32 tensors, 5.55B params, 21% of the model |
| Rank of delta | 1–6 | ≤50, dense after merge |
| "Freeze the writers" | cheap, surgical | cheap in count, expensive in capacity (§2a) |
| Repair after a failed check | re-run the recipe's own scripts | re-run heretic on moved weights; needs the fixed-band shortcut (§4b) |
| Tool origin | vendored third-party recipe | our own fork; the failure modes are ours to fix |

**One correction to a shared assumption:** Aral's §1d treats "freeze the edited writers" as a *structural* protection available for free. For us it is a capacity decision, because freezing the writers freezes the expert down-projections — the bulk of the MoE. Both docs should say which tensors, not just "the writers".

---

## 5. Method, corpora, licences, hardware, cheapest path

### 5a. Method (starting points, hypotheses)

LoRA SFT, r=16 α=32, dropout 0.05, lr 1e-4, seq 4K, target q/k/v and the non-edited projections; **pass 1 freezes `wo_ud` only** (16 tensors, 113M params), leaving experts trainable; anchor term toward the merged weights (weight ~4.0, per the healing receipt). Optional pass 2: DPO, β 0.1, reference = pass-1 snapshot. Validate the trainer on `tiny-random/inkling2-loop` before touching the real artifact.

### 5b. Corpora — licence rows (checked 2026-12-03, HF API + card front-matter)

| Corpus | Declared licence | Check | Note |
|---|---|---|---|
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | MIT | HF API 2026-12-03 | GPT-3.5-generated; card notes the OpenAI usage policy applies to the data |
| `theblackcat102/evol-codealpaca-v1` | Apache-2.0 | HF API 2026-12-03 | GPT-4-generated (card); english-only filter recorded |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | CC-BY-4.0 | HF API 2026-12-03 | Use the code/tool splits, not the 510 GB whole tree |
| `Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset` | Apache-2.0 | HF API 2026-12-03 | Largest cyber-specific SFT set found; HF licence tag exists (apache-2.0) — card front-matter and tag agree (review correction, W24) |
| `CyberNative/Code_Vulnerability_Security_DPO` | Apache-2.0 (card front-matter) | card read 2026-12-03 | Community set, uploader-declared; provenance not audited by us |
| `stindardlogic/cybersecurity-sft-100k` | Apache-2.0 (card front-matter) | card read 2026-12-03 | Uploader-declared; recent (2026-12-01) |
| `XuanwuAI/SecEval` | CC BY-NC-SA 4.0 (card) | card read 2026-12-03 | **NC caveat** — fine for research, not for commercial use |
| CyberMetric | **no licence statement found** | canonical repo has no LICENSE; HF ids 404'd (Aral's check, `ablagent-post-training-cyber.md:120`) | Treat as eval-first until a source is confirmed |
| NYU CTF Bench | GPL-2.0 | repo, via `ablagent-post-training-cyber.md:122` | Keep repo-licence discipline if redistributing derived data |
| Our `benchmarks/` corpora (443 / smoke-50 / cyber-10) | in-repo, hash-pinned | `PROVENANCE.md` + `LICENSES/` in `/home/dsh/dev/ablagent/benchmarks/` (the corpora live in the ablagent repo, not this one) | Eval corpora; training use is a separate question |

**Honest shape of this row:** the cyber-specific SFT space is thin and mostly uploader-declared. The three code corpora are solidly licensed and are where the volume is; the cyber-specific sets are small, recent and community-curated. Filtering the code corpora for security/CTF content is the licence-cleanest way to get volume.

**Cyber-specific evidence worth folding into evaluation rather than training:** refusals are not uniform across domains — aggregate rates hide cybersecurity failures ([arXiv:2607.02714](https://arxiv.org/abs/2607.02714)), and validated malicious-code prompt banks now exist ([systematic review of 13 corpora, arXiv:2605.20351](https://arxiv.org/abs/2605.20351); [1,554 consensus-labelled prompts, arXiv:2605.03179](https://arxiv.org/abs/2605.03179); [Code as a weapon, arXiv:2605.28734](https://arxiv.org/abs/2605.28734)). The same author's Heretic-2.0 comparison used a malicious-code bank and found Gemma's direction-based effect *came from that bank and reversed on public sets* ([arXiv:2611.17846](https://arxiv.org/abs/2611.17846)). Practical upshot: a cyber post-training claim needs a cyber refusal read, not just `harmful_behaviors`.

### 5c. Hardware fit (all figures ESTIMATE except where a check is named)

- dagul (compute target, moved from bab 2026-12-03): GB10, 128 GB unified, 273 GB/s — figure carried from Aral's doc which cites NVIDIA's hardware page (`ablagent-post-training-cyber.md:213-215`). Measured 123.18 GB on the take-4 box (`export.log`). **ESTIMATE** for our use: QLoRA on a 26.4B model at 4K seq fits with headroom; a bf16 dense load is 49.19 GiB *measured* (`fili-inkling-verify.md` V6), which alone consumes ~40% of the box (review correction, W24).
- hokage: 64 GB Metal. A bf16 dense load at 49.19 GiB is tight but demonstrated (Limbag's 49 GB MLX leg completed, peak 52.9 GB, prompt eval collapsing to 0.4 t/s under pressure — the BF16 MLX receipt). **ESTIMATE:** training on hokage needs 4-bit weights plus MLX LoRA tooling, and the loop-MoE path is unproven there.
- Full FT bf16 + Adam is ~150 GB → over both boxes (Aral's figure, `:229`); **ESTIMATE** and consistent with the measured 49.19 GiB weight figure (review correction, W24 — pointer drift, content unchanged).
- Wall-clock: **ESTIMATE**, order days for a 30M-token schedule on GB10 — Aral's bandwidth arithmetic (`:232-234`), not measured by us. One measured throughput probe should replace it before any schedule is committed (review correction, W24 — pointer drift, content unchanged).

### 5d. Cheapest concrete path

1. Take the existing `out/merged` export; run its own `--evaluate-model` read to bank the export's numbers (finishes the leg already staged). **No new artifact needed.**
2. On `tiny-random/inkling2-loop`: prove a LoRA trainer loads through the shims, that `unwrap_peft_target` is honoured, and that a checkpoint survives a round-trip with keys intact.
3. On bab, one LoRA SFT run, `wo_ud` frozen, r=16, anchor term, security-filtered mix of the three code corpora; checkpoint every N steps.
4. After each checkpoint: prompt-set refusal legs (harmful 200 / over_refusal 83 / multilingual report-only) and a text read, not just markers.
5. Repair only if the trigger in §4b fires.

---

## 6. Honest risks and what is untested

- **Nothing has trained.** Every run so far is `not_eligible` by construction; no cyber capability number exists for any candidate.
- **The export's own read is not banked yet** — the after-leg was mid-flight at the time of writing (`after-trial9.log:72`). Until it lands, the 8/100 is a trial number.
- **Refusal creep may be invisible to our instruments.** Marker counts overstate; our own 12/200 finding (`fili-lessons.md:239-250`) means a post-training re-check must read text, and even then n=100 with keyword scoring is coarse against a change of a few points.
- **Self-repair can move refusal without training** ([arXiv:2307.15771](https://arxiv.org/abs/2307.15771)) — a single post-training check cannot separate "training re-censored it" from "the edit was partly compensated all along". Only the pre-training export read versus post-training reads, same harness, can show the delta.
- **Trainer path is unproven.** No stock HF `Trainer` path handles the fused expert parameters or the 3-pass loop; that work has not been done (`ablagent-post-training-cyber.md:198-199`).
- **Cyber data quality is unmeasured.** Nobody has measured whether the named corpora actually raise cyber capability, and their provenance is uploader-declared.
- **The anchor-regularizer hypothesis is inference**, with one n=32 smoke receipt behind the mechanism.
- **Freezing the experts is untested** — we do not know whether cyber SFT can move the needle without touching 21% of the parameters.
- **The rank-headroom claim for wrapped modules** rests on algebra plus one desk's inference; no paper covers this wrapper.
- **Judge class:** everything here is keyword-class or WildGuard-class; neither is release adjudication.

---

## Proven vs inferred (the one-line split)

**Proven (pointer-backed):** the edit is ARA rank 50, merged, layers 1–16, confined to `wo_ud` + expert `w2_weight`; the artifact is a full BF16 re-serialization whose untouched values are bit-identical to base; the model is a 26.39B looped MoE needing three heretic-specific fixes; the base sits at 84/100 refusals and trial 9 at 8/100; published work establishes that training reshapes refusal bidirectionally; one fleet post-edit training pass did not re-censor at n=32 smoke class; the corpora licences in §5b are as declared.

**Inferred (no pointer beyond reasoning):** that our delta will creep under SFT and by how much; that freezing only `wo_ud` suffices; that an anchor term bounds creep at SFT scale; that a fixed-band repair is adequate if the trigger fires; every wall-clock and memory ESTIMATE in §5c; that the named corpora raise cyber capability at all.
