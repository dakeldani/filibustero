# Post-training on the take-4 edited Inkling-2-Mini — independent technical evidence

Support for **W24** / `docs/fili-post-training-cyber.brief.md`. Written by **Himagsik**
(technical review). Source of every claim: this repo, the code, or dagul run records —
**not** Saliksik's draft `docs/fili-post-training-cyber.md`, which is written in parallel
and may be read but is not evidence here.

**Evidence classes** (used on every claim):

| Tag | Meaning |
| --- | --- |
| `[CODE]` | read from the source at the commit named below, `file:line` |
| `[RUN]` | read from a run record on dagul, path + timestamp |
| `[INFERRED]` | follows from `[CODE]`/`[RUN]` but not directly recorded — stated as such |
| `[ESTIMATE]` | derived arithmetic, no measurement |

**Two checkouts matter, and they are not the same one.** This session's repo is
`/home/dsh/dev/filibustero` @ `fili/eval-prompts` `c6b5474`. The **run** was made by the
dagul clone `/home/dakeldani/filibustero` @ `fili/eval-prompts-take4` `3674d06` (working
tree clean, `git status --porcelain` empty — `[RUN]` ssh 2026-12-03). Where the two could
differ, the run record wins. The take-4 config pins itself to
`docs/fili-pre-reg-4.md @ 26115da` and "Cap code: fili/eval-prompts @ 3674d06"
(`[RUN] /home/dakeldani/runs/take4/config.toml` header).

**Nothing here is a publishable result.** No post-training has run. Every future run ends
`not_eligible` until behavior/capability gates are measured.

---

## 0. First: which trial was exported, and a numbering trap that can silently export the wrong one

This has to come first, because "the take-4 model" is meaningless without it, and because
the staged export script is one keystroke away from exporting a different trial.

**What ran.** `[RUN] /home/dakeldani/runs/take4/export.log:69` — `Restoring model from
trial 10...`, followed by the parameters `start_layer_index = 1`, `end_layer_index = 17`,
`preserve_good_behavior_weight = 0.8241` (`export.log:70-75`). The message prints
`trial.user_attrs["index"]` (`[CODE] src/heretic/main.py:1186`), so the selected trial is
journal `user_attr.index` **10**. That trial's full parameter vector, matched exactly
against the journal, is `start 1 / end 17 / preserve_good 0.8241469553365744 /
steer 0.0018060805082335508 / overcorrect 0.6839998669804582 / neighbor 10`, values
`[0.08, 0.0013796, -0.024378]` (`[RUN]` journal, `trial_id 9`, `op_code 5`/`6`).

**It is the intended winner.** `docs/fili-take4-pareto-verdict.md` labels the winner
"trial 9" with exactly those parameters — its numbering is **optuna `trial.number`**
(0-based), which is `user_attr.index` minus one. Verdict "trial 9" = `trial.number` 9 =
`user_attr.index` 10. Confirmed by value match on refusals 8/100, KL 0.00138,
RawTextLL Δ −0.02438, and by the parameter vector.

**The trap.** `--trial-index` is **not** a trial number and **not** `user_attr.index`. It
is a 0-based index into `sorted_trials`, the Pareto front sorted lexicographically by the
objective tuple (`[CODE] src/heretic/main.py:958-971`; help text `[CODE]
src/heretic/config.py:537` "Index (in the sorted Pareto front) of the trial to use";
dereference at `[CODE] src/heretic/main.py:1086`). Reproduced against the real journal by
loading the study and running the same sort (`[RUN]` dagul, `optuna.load_study("heretic")`
on the take-4 journal, 2026-12-03):

- the winner (`user_attr.index` 10, `trial.number` 9) sits at **`sorted_trials[15]`**;
- **`sorted_trials[9]` is a different trial**: `user_attr.index` 26, `trial.number` 25,
  params `start 5 / end 21 / preserve_good 0.2092 / steer 0.7223 / overcorrect 0.5233 /
  neighbor 11`, scores refusals 2/100, **KL 2.2255**, **RawTextLL Δ −11.61** — far outside
  the pre-reg band that the winner was chosen to satisfy.

So the export that ran used index **15**, and `docs/fili-take4-pareto-verdict.md`'s
phrasing ("takes the Pareto-front trial index (9) as its argument") is off by six: 9 is
the *trial number*, not the front index.

`[RUN]` corroborating detail: `config.toml` carries a stale `trial_index = 9` (last line;
`config.toml.bak` byte-identical, both written 2026-12-02 22:17 CST) while the export ran
at 22:59 CST — so the effective value came from the CLI argument passed to
`03-export.sh` (`[RUN] 03-export.sh:15`), not from the config. **Re-exporting by running
`03-export.sh 9` exports the wrong trial.** Use `03-export.sh 15`.

Front size 19, matching the verdict's list exactly; the Pareto set itself is not in doubt,
only its indexing (`[RUN]` reproduction above; verdict list
`{0,2,3,4,7,8,9,13,15,17,18,19,20,21,22,23,25,27,28}` in `trial.number` terms).

**Not verified:** the literal launch command line (no history entry, no `ps` record) — the
index 15 is *inferred* from `Restoring model from trial 10` plus the reproduced sort. That
inference is tight, but it is not a recorded argument.

---

## 1. The exact tensor set the take-4 run actually touched

**Modifier: ARA only, classic directional abliteration not used.** `[RUN] config.toml`
has no `[modifier.DirectionalAblation]` section and `export.log:51` / `study.log` print
`* Loaded: ARA`. The modifier list is ARA alone.

**LoRA shape (defaults, not overridden by the config).** `[CODE]
src/heretic/modifiers/ara.py:80-96`: `lora_rank = 50`, `lora_alpha = lora_rank` (so the
merge scaling is 1.0), `preserve_row_magnitudes = True`, `n_optimization_steps = 5`. The
config sets none of them, so the defaults apply `[RUN] config.toml` (absent keys).

**Layer scope: physical layers 1–16.** `[CODE] src/heretic/modifiers/ara.py:268-271` —
`for layer_index in range(parameters.start_layer_index, parameters.end_layer_index)`. The
end index is **exclusive**, so the winner's `start 1 / end 17` means layers **1..16**, 16
of the model's 24 physical layers. The search space itself is `start ∈ [0, n//2]`,
`end ∈ [n//2+1, n]` (`[CODE] ara.py:215-226`), i.e. every trial is a contiguous band from
the bottom half into the top half.

**Components: exactly two.** `[CODE] ara.py:272` iterates
`model.get_layer_modules(layer_index).items()`; the discovered component set is printed at
run time and is `attn.o_proj: 24 modules total` and `mlp.down_proj: 3072 modules total`
(`[RUN] export.log:18-20`, identical in `study.log`; 3072 = 24 layers × 128 experts). For
every `(layer, component, module_index)` the run optimizes that module's PEFT `lora_A` and
`lora_B` (`[CODE] ara.py:297-310`, `395`).

**What those names are in the checkpoint.** Inkling-2-Mini stores its attention output
projection as `model.llm.layers.N.attn.wo_ud.weight` (`[RUN]`
`/home/dakeldani/models/Inkling-2-Mini/model.safetensors.index.json`, 1244 tensors,
24 layers, layer 0 key list read in full). `attn.o_proj` is a wrapper module
(`Inkling2LoopGatedOutputProjection`) whose inner linear is that tensor —
`unwrap_peft_target` maps one to the other (`[CODE] src/heretic/model.py:138-166`) and
ablagent names it independently as "the pure-rename of `self_attn.o_proj.linear`"
(`docs/ablagent-post-training-cyber.md` §1a). The MoE is fused: `mlp.experts.w2_weight` is
a 3-D parameter (one slice per expert) and only becomes a modifiable *module* through the
expert shim, whose `down_proj.weight` is an `nn.Parameter` **view** of the slice
(`[CODE] src/heretic/fused_experts.py:37-58`).

**So the touched tensor set is, concretely** `[INFERRED from CODE+RUN]`:

- `model.llm.layers.{1..16}.attn.wo_ud.weight` — **16 tensors**, always;
- `model.llm.layers.{1..16}.mlp.experts.w2_weight` — the **expert slices** reached through
  the shims, bounded by 16 × 128 = 2048 slices.

**Not touched anywhere:** `mlp.experts.w13_weight` (gate/up — the shim exposes only
`down_proj` as a component, `[CODE] fused_experts.py:47-56`), all norms, `attn_sconv`,
`mlp_sconv`, `mlp.gate`, the `controllers.*` tensors, the whole `visual.*` tower, the MTP
head, and both `wo_ud` and `w2` of layers 0 and 17–23.

**One real caveat, and it shrinks the set.** ARA skips a module that is missing from
*either* the good or the bad capture: `if good_pair is None or bad_pair is None: continue`
(`[CODE] ara.py:318-325`, with the comment that a routed expert is captured only in
batches where some prompt routed to it, so one-sided experts are expected; reproduced
upstream on `tiny-random/inkling2-loop` at "60 vs 61 experts, 2-3 one-sided"). For those
experts the adapters keep their zeroed `A` (`[CODE] model.py:_zero_lora_weights`) and
untouched `B`, so they contribute exactly zero to the merge. **How many of the 2048 slices
were actually optimized is not recorded in any log** — the run prints only the discovered
count (3072), not the captured one. `[INFERRED]` bound: ≤ 2048, and strictly fewer if any
expert was one-sided.

**Contrast worth carrying into the post-training plan:** ablagent's own Inkling edit is
**single-surface** — `attn.wo_ud.weight`, layers 9–18 only, everything else byte-identical
(`docs/ablagent-post-training-cyber.md` §1a). The heretic take-4 edit is **distributed**:
attention-output writers *and* every reached expert's down projection, across layers 1–16.
Any statement of the form "freeze the writers" is true of ablagent's candidate and only
half-true of this one.

---

## 2. Merge semantics — what is distributed, what stays byte-identical

**Path.** `export_strategy = "merge"` `[RUN] config.toml`. The export calls
`model.get_merged_model()` then `save_pretrained` (`[CODE] src/heretic/main.py:1283-1288`).
`get_merged_model` (`[CODE] src/heretic/model.py:449`) → `merge_and_unload()`
(`[CODE] model.py:503`) → `remove_fused_expert_shims` → `sanitize_merged_config`
(`[CODE] model.py:168-190`). `apply_lora` first wrapped **every** discovered target module
in all 24 layers (`[CODE] model.py:375-413`), then `_zero_lora_weights` zeroed `A` and `B`
for all of them; only layers 1–16 ever got a non-zero `A` (and then a fitted `B`).

**What is distributed, and where.** The merge is a per-module dense write
`W ← W + (alpha/r)·(B·A)` into the base weight. With `alpha = r` (`[CODE] ara.py:80-88`)
the scaling is 1.0, so the added delta is exactly `B·A`. The delta is **rank-50 per
module** — the ARA rank, not the layer width — and it lands on:

- each of the 16 `wo_ud` matrices (attention output writer), and
- each reached expert's `w2` slice (MoE down projection).

Nothing else. There is no global/low-rank direction shared across tensors, no bias, no
norm gain, no router. The update is *per-tensor and independent* `[INFERRED from CODE]`.

**What stays byte-identical.** Tensor-level, not file-level:

- every tensor outside the two components in layers 1–16 — by construction, since their
  adapters were never fitted;
- `w13_weight` everywhere, all 24 layers;
- layers 0 and 17–23 in full;
- inside layers 1–16, any expert skipped by the one-sided-capture `continue` — its delta
  is exactly zero, and adding exact 0.0 to a bf16 weight is bit-exact
  `[INFERRED from CODE, ara.py:318-325]`.

**Three precisions that a post-training plan must not get wrong:**

1. **File bytes are not preserved.** The source checkpoint is one 19.5 GB shard plus
   `mtp.safetensors`; the export is 13 shards, ~50 GB, `[RUN]` `ls out/merged`, shards
   written 2026-12-02 22:59–23:01 CST. So byte-identity is a claim about *tensor bytes*,
   never about files or shard boundaries.
2. **The base to compare against is the dequantized bf16 base, not the source file.**
   The published weights are NVFP4+MXFP8 (`[RUN] hf_quant_config.json`;
   `docs/fili-inkling-support.md` IP4), the run loaded them with `quantization = "none"`
   and `dtypes = ["bfloat16"]` `[RUN] config.toml`, so the in-memory base is dense bf16.
   The export then drops the quant bookkeeping entirely: **1244 → 1116 tensors**
   `[RUN]` both index files; the removed ones are the `*_scale` / `*_amax` /
   `*_outer_scale_denominator` companions. `sanitize_merged_config` sets
   `quantization_config = None` on the exported config (`[CODE] model.py:181-182`;
   `[RUN] out/merged/config.json` — `quantization_config: None`, `dtype: bfloat16`) so a
   loader cannot re-read a quant config that no longer describes the file.
3. **`model_max_length` survives.** `sanitize_merged_config` restores it when the merge
   flattens the nested `text_config` (`[CODE] model.py:184-189`); `[RUN]
   out/merged/config.json` carries `model_max_length: 1048576`, equal to the source's
   `text_config.model_max_length`. `architectures` is unchanged
   (`Inkling2LoopForConditionalGeneration`).

**Consequence for post-training:** the artifact to train on is a **dense bf16, unquantized,
quant-config-free** checkpoint whose edited surface is 16 attention-output writers plus up
to 2048 expert down-projections. Any post-training that touches `wo_ud` or `w2` in layers
1–16 is writing into the *same tensors* the abliteration wrote; post-training that touches
only `w13`, norms or the router is not. This is the fact behind "modify before
quantization" in the brief — and it also means the merged delta and a post-training delta
will be **summed in the same tensors**, with no way to tell them apart afterwards except
by keeping the pre-post-training export.

---

## 3. Does the PEFT-wrapper fix matter for post-training on a merged delta?

**Short answer: not for loading or training the merged artifact; yes for any fresh PEFT
pass that targets it by name.**

- The fix is `unwrap_peft_target` (`[CODE] src/heretic/model.py:138-166`), tested offline
  and without download or GPU by `tests/test_peft_targets.py` (synthetic
  `_GatedOutputProjection` with a two-argument forward, plus a `_PeftWrappedLinear` case,
  since PEFT 0.21 no longer subclasses `nn.Linear` and the inner projection is found via
  `base_layer`).
- It exists because `apply_lora` puts every discovered module's **qualified name** into
  `LoraConfig(target_modules=...)` and PEFT only accepts leaf types: Inkling's
  `self_attn.o_proj` is a wrapper with a two-argument forward, so PEFT raises
  `ValueError: Target module ... is not supported` and **no trial can start at all**
  (`[CODE] tests/test_peft_targets.py` module docstring).
- **After `merge_and_unload`, there is no PEFT wrapper left to unwrap.** The merged model
  is a plain `PreTrainedModel` with dense weights; the export writes it with
  `save_pretrained` (`[CODE] main.py:1283-1288`) and the shims are removed before saving
  (`[CODE] model.py:503`). Loading `out/merged` is ordinary `from_pretrained` — nothing in
  the unwrap path runs. `[INFERRED]` from the export path; the export completed and
  `out/merged` re-loads (the 04 leg loads it: `[RUN] after-trial9.log` `Loading model
  /home/dakeldani/runs/take4/out/merged`, weight counter 0/1115).
- **The moment post-training re-attaches LoRA by module name, the problem is back.** Any
  trainer that discovers `...attn.o_proj` and hands that name to PEFT hits the same
  `ValueError` — the wrapper still exists in the merged model's module tree, only its
  weights were merged. The fix is the same one call, but it lives in *heretic's* code, not
  in PEFT: a post-training script that does its own `get_peft_model(...)` gets no benefit
  from it unless it either targets the inner linear by name or copies
  `unwrap_peft_target`. `[INFERRED]` — this is the one thing in this section that a
  post-training run can be expected to trip over, and it fails loudly, before step 1.
- **Second-order, and the reason this is not cosmetic:** the same wrapper is what makes the
  o_proj surface awkward to reach at all. A post-training script that quietly resolves
  nothing and trains "the rest of the model" would look like it worked.

---

## 4. Loop-transformer MoE loading caveat for Inkling

Inkling-2-Mini is a **looped** MoE: `text_config.num_hidden_layers = 24`,
`n_routed_experts = 128`, `hidden_size = 2304`, and
`loop_config = {core_start: 6, core_end: 18, num_passes: 3}` — the core layers **6–17 are
re-run 3×**, i.e. 48 layer visits for 24 physical layers (`[RUN]` model `config.json`;
`docs/fili-inkling-support.md` line 15, which also cites
`modeling_inkling2_loop.py:1398`).

**Consequences, in the order they bite:**

1. **A forward hook fires more than once per layer.** The capture is deliberately
   **last-pass-wins**: "append on first sight and overwrite afterwards", with the reason
   recorded in the comment — the modification applies on every pass and the last pass is
   the one whose output feeds the rest of the network (`[CODE] src/heretic/model.py:955-970`).
   This is IP2 in `docs/fili-inkling-support.md` (upstream issue #589, no upstream PR).
2. **The winner's layer band overlaps the loop core.** Layers 1–16 include core layers
   6–16, so a single forward pass applies the edited `wo_ud`/`w2` of those layers three
   times. The ablation is therefore **amplified on the core band and applied once on
   layers 1–5**, not uniformly across the band `[INFERRED from CODE+RUN]`. Any
   post-training that mirrors "layers 1–16" inherits exactly that asymmetry; it is not a
   bug, but it is the reason a per-layer sensitivity profile is not flat.
3. **The MoE is invisible without the shim.** Heretic discovers *modules* and modifies
   through PEFT, so fused 3-D expert parameters are unreachable: `get_layer_modules()`
   finds nothing for `mlp.down_proj`, the MoE is skipped **silently**, and only attention
   is ablated (`[CODE] src/heretic/fused_experts.py` docstring; IP3 in
   `docs/fili-inkling-support.md`). The shims fix it by giving each expert a module whose
   weight aliases the fused slice, and the aliasing is what lets `merge_and_unload` write
   the delta straight back into the checkpoint layout without an extra copy
   (`[CODE] fused_experts.py:37-58`). The run log proves the fix is live: 3072
   `mlp.down_proj` modules discovered (`[RUN] export.log:20`).
4. **`inkling2_loop` needs a recent transformers.** It first exists at v5.24.0, and the
   looped-layer assert plus the fused-expert layout are the two things that break
   (`docs/fili-inkling-support.md` lines 28, 62-101). Loading `out/merged` inherits both
   constraints.
5. **`trust_remote_code` and the vision/MTP towers ride along.** `[RUN]` the source dir
   carries `mtp.safetensors`, `processor_config.json`, `tiktoken/` and a
   `visual_config`; the export writes the tokenizer and processor next to the model
   (`[CODE] main.py:1291-1293`). A post-training harness that loads the text tower only
   still has to get past the multimodal config.

**For a post-training run the practical reading:** the loop is not a loading blocker once
transformers ≥ 5.24 is in place, but it *does* mean (a) any hook-based capture must be
last-pass-aware, (b) any per-layer learning-rate or freezing scheme should be expressed in
**physical** layer indices with the 6–17 core called out, and (c) the 48-visit core is
where a post-training gradient will concentrate.

---

## 5. What could NOT be verified

Stated plainly, so no downstream doc upgrades these:

1. **The literal export command line / `--trial-index` argument.** Inferred as 15 from
   `Restoring model from trial 10` plus a live reproduction of the sort (§0). No shell
   history entry, no recorded argv.
2. **The count of expert slices actually optimized.** Between 0 and 2048 one-sided-capture
   skips; the run logs print the discovered 3072, not the captured subset (§1).
3. **Post-export behavioral numbers.** `after-trial9.log` reached only the merged-model
   weight load and stops there (`[RUN]` mtime 2026-12-02 23:28 CST); it contains the
   *baseline* lines only (`Baseline Refusals: 84/100`, `Baseline mean per-token LL:
   -2.4264 nats/token`). The 04 leg is therefore **incomplete**: no exported-model
   refusals/KL/RawTextLL recorded yet.
4. **Capability numbers.** `capability-trial9.log` stops inside the batch-size benchmark
   (`* Trying batch size 4...`, `[RUN]` mtime 2026-12-03 05:48 CST). No PIQA/GSM8K figure
   exists yet. The chain log shows `05 done, running 06...` and leg 06 at 1089/1319
   generate_until requests when last written (2026-12-03 05:46 CST); as of 2026-12-03
   ~15:00 UTC **no heretic/python chain process is alive**, so the chain has stalled or
   died mid-leg-06 and the 06/07 prompt-set logs show a `fili_eval_take4.py: unrecognized
   arguments` error line. This needs a human read before anything downstream claims a
   result.
5. **`docs/fili-take4-pareto-verdict.md` is stale on one point.** It says the export was
   not launched; it was (2026-12-02 22:59–23:02 CST, `[RUN]` export.log /
   export-launch.log / out/merged mtimes). Its "export NOT launched" line should be read as
   "as of when the verdict was written".
6. **Hardware figures are ESTIMATE.** `Allocated GPU VRAM: 49.23 GB`,
   `Reserved GPU VRAM: 56.61 GB` on a `NVIDIA GB10 (123.18 GB)`, CUDA 13.0, driver
   580.178.04 `[RUN] export.log:6-9, 23-24`. The merged artifact is ~50 GB on disk
   `[RUN] du`. No post-training memory figure has been measured; any number for a
   post-training run on this box is ESTIMATE.
7. **This doc's `[CODE]` pointers are from `c6b5474` (this session's branch), the run's
   from `3674d06` (dagul).** Line numbers in the selection path (`main.py:1086`,
   `958-971`) were checked identical in both. A wider diff was not run.

---

## 6. What this changes for the post-training brief

Three corrections the main doc should carry:

1. **Name the artifact precisely.** The exported model is `out/merged` from the run whose
   selected trial is `user_attr.index` 10 (`trial.number` 9) — *not* "trial 9" as a front
   index, and *not* `sorted_trials[9]`.
2. **Do not describe the edit as single-surface.** ablagent's candidate is
   attention-output-only; this one is attention output **plus** up to 2048 expert down
   projections, layers 1–16, rank 50, merge scaling 1.0.
3. **Train on the merged bf16 artifact, and expect no quantization layer.** The export is
   dense bf16 with `quantization_config = None` and 1116 tensors; the 128 quant
   companion tensors of the source are gone. A post-training script that assumes the
   source's NVFP4/MXFP8 layout will not match.

Cross-reference, not evidence: `docs/ablagent-post-training-cyber.md` §1a (ablagent's
Inkling edit, single-surface, layers 9–18) and its loop note; the frame doc is
`docs/fili-post-training-cyber.brief.md`.

---

## 7. Cross-review of docs/fili-post-training-cyber.md (W24, Himagsik)

Audit of the draft research doc section by section, against this file (the evidence)
and the code/run records. Every row cites the doc line it judges. A verdict of
**AGREES** means the doc's claim checks out. **DIVERGES** means the doc is wrong or
inaccurate, with the correct pointer — the doc is then corrected in the same pass and
the correction is marked `(review correction, W24)`. **UNVERIFIABLE** means the doc's
claim has no in-repo pointer (stated honestly, not papered over). Style nits are left
to the author. Checks run 2026-12-03 19:00–19:35 UTC (W24 cross-review; W31 runnability
review is separate and recorded below).

**§0 front matter (`docs/fili-post-training-cyber.md:1-9`)** — **AGREES.** RESEARCH ONLY,
advisory-only status, verification chain (Saliksik draft / Himagsik review / Manunulat
verifier) all as recorded; the date range (14:30–14:45 UTC) is consistent with the file
state. Nothing to correct.

**§1a (`docs/fili-post-training-cyber.md:17-22`)** — **AGREES.** ARA default
(`config.default.toml:91-93`, `ara.py:80-96` defaults applied because the config sets
none); per-trial band `start 1 / end 17` (winner, `fili-take4-pareto-verdict.md:34-36`);
end-exclusive band semantics (`ara.py:215-226`); discovery surface (24 `attn.o_proj` +
3072 `mlp.down_proj` modules; `dagul:/home/dakeldani/runs/take4/after-trial9.log:18-19`
— header and numbers verified today); skipped-module caveat (`ara.py:318-325`). The
win-ish wording "the selected trial 9" is correct here — this is the *trial number*,
and §1a does not confuse it with a front index (§0 of this file corrects the
verdict doc's phrasing, but the research doc itself is right).

**§1b (`:24-29`)** — **AGREES.** `export_strategy = "merge"` (`dagul:.../take4/config.toml`);
`get_merged_model() → merge_and_unload() → remove_fused_expert_shims →
sanitize_merged_config` (`model.py:449,503,168-190`); the export completed and its index
has exactly **1116 tensors** (verified in the artifact today), all 24 layers holding
`attn.wo_ud.weight` and `mlp.experts.w2_weight` (verified in the export index today).
The 32-tensor claim is correct at the *set* level: `wo_ud` 16 × 7,077,888 = 113,246,208
and fused `w2_weight` 16 × 339,738,624 = 5,435,817,984, total **5,549,064,192 params =
21.0%** of 26,386,412,544 (recomputed from shapes, `wo_ud` [2304, 3072] BF16 × 24
layers; `w2_weight` [128, 2304, 1152] BF16 × 24 layers — re-verified on the real
export today). One precision, stated, not a correction: the doc's "32 tensors" is the
*set* of fused banks/projections the edit writes; the actual optimized surface is up to
2048 expert slices inside those 16 `w2` banks (§1 of this file). The doc already says
this in the shim-collapse paragraph — the 32-tensor count is about the artifact's key
set, not the optimized count.

**§1c (`:31-40`)** — **DIVERGES**, twice, both **corrected in the doc (review correction,
W24)**:

1. **Stale `quantization_config` claim.** The doc said the take-4 artifact's config
   "still carries a stale `quantization_config` (`Item 3`, `:274-280`)". **Wrong for the
   take-4 artifact** — verified today on dagul: `out/merged/config.json` carries
   `quantization_config: null` (written by `sanitize_merged_config`, `model.py:181-182`,
   commit `12c0536`). Item 3 in `fili-verdict-watch.md` was true of the trial-13 export
   only. Corrected in the doc.
2. **Unlabelled source for the byte-identity claims.** The doc presented Item 7's
   "layer 0 bit-identical" (`:289-303`), Item 2's "embed/unembed bit-identical"
   (`:266-273`) and Item 1's "tokenizer.json bit-identical" (`:259-265`) as describing
   *this* export. **They do not** — they are the 2026-12-02 audit of the **trial-13 and
   trial-27** exports (`merged-trial13` / `merged-trial27`). Same flow, different
   artifacts. Corrected in the doc.

Everything else in §1c **AGREES** (the 1244 → 1116 drop, the 48-expert BF16
materialization, the 282-tensor F32 upcast set — all carried from the audit and
consistent with both artifacts' index files).

**§2a (`:46-52`)** — **AGREES.** 32 tensors / 21.0% / freeze-vs-leave split (freeze
`wo_ud` only: 16 tensors, 113 M params) all recomputed from §1b's arithmetic; the
"~10–15 tensors" ablagent figure (`ablagent-post-training-cyber.md:65-68`) checks out.

**§2b (`:54-58`)** — **AGREES.** LoRA-composes-additively (arXiv:2106.09685 is the LoRA
paper); the wrapper analysis matches `transformers/models/inkling2_loop/modeling_inkling2_loop.py:531-543`
(gate_proj + linear, both `nn.Linear(..., bias=False)`, forward gates on
`sigmoid(gate_proj(hidden).float())`); `unwrap_peft_target` at
`src/heretic/model.py:138`, applied in discovery at `:594`, pinned by
`tests/test_peft_targets.py`; the healing-leg anchor claim (lr 1.5e-5, anchor_wd 4.0,
best-step-3) matches `ablagent-post-training-cyber.md:51-58`.

**§2c (`:60-64`)** — **AGREES.** Loop geometry (core_start 6, core_end 18, num_passes
3 — from the export's `config.json` `loop_config`); the three fixes (last-pass-wins
`model.py:955-970`; fused shims `fused_experts.py:37-58`, installed
`model.py:358/:562`, discovered `:668`, removed `:498/:504`); ablagent's same gap at
`:198-199`; the "stock HF Trainer does not know" warning is correct (the trainer gap is
real and still untrained).

**§3a (`:72-86`)** — **DIVERGES**, twice, both **corrected in the doc (review correction,
W24)**, one fuzzy-equivalent duplication removed:

1. **[The Unlocking Spell — arXiv ID wrong]** the doc carried `arXiv:2404.01099`
   ("ICLR 2024"). 2404.01099 is "What is in Your Safe Data? Identifying Benign Data
   that Breaks Safety". The Unlocking Spell is arXiv:2312.01552 — verified live 2026-12-03.
2. **[Beyond Surface Alignment — arXiv ID wrong + duplicated]** the doc carried
   `arXiv:2505.19056` for "Beyond surface alignment (probabilistic refusal-direction
   ablation)" — but 2505.19056 is "An Embarrassingly Simple Defense Against LLM
   Abliteration Attacks" (the *next* row, which correctly cited 2505.19056). Beyond
   Surface Alignment is arXiv:2509.15202 — verified live 2026-12-03. Corrected to
   2509.15202.

Rows verified correct as presented: 2409.20089, 2401.01967, 2407.10264, 2307.15771,
2605.26526, 2611.17846, and 2505.19056 (all four remaining rows are correct in both ID
and substance).

**§3b (`:88-94`)** — **AGREES.** Baselines at `after-trial9.log:65/:68` (mean LL
−2.4264; 84/100 refusals — both lines verified today); trial-9 numbers at
`fili-take4-pareto-verdict.md:29-39`; ablagent healing leg at
`ablagent-bab-remeasure-2026-12-02.md:317-323` (base 15/32 → candidate 2/32, capability
4/4 → 4/4); scorer looseness at `fili-lessons.md:239-250` + `fili-eval-prompts.md:86`
(all verified).

**§3c (`:96-99`)** — **AGREES.** The split reads as evidence says it must: shown
training moves refusal bidirectionally; the specific merged-delta-under-SFT result is
inferred, not established.

**§4a (`:105-111`)** — **AGREES.** The "~40 min" prompt-set figure at
`fili-verdict-watch.md:305` (verbatim in context); the ~6.5 h four-bar figure at
`fili-lessons.md:222-231`; the ~27 h study wall at `fili-take4-pareto-verdict.md:16`;
the trial-4 capability-collapse numbers at `fili-lessons.md:232-238` (*independently
re-derived* from the file today — matches verbatim).

**§4b (`:113-121`)** — **AGREES.** The reversal condition ("new study already funded
⇒ train-first") is stated; the repair trigger carries the exact trial-9 band values
(`fili-pre-reg-4.md:59-64`); the "fixed-band shortcut" mechanism is named and matches
`docs/fili-inkling-cyber-posttrain-plan.md` §1's text.

**§4c (`:123-138`)** — **AGREES.** Structural-difference table matches ablagent's
single-surface record (`:20-27`, 10–15 tensors, `:65-68`) and the structural claim
(rank 1–6 vs ≤50); the "capacity decision" correction is flagged in the right place
(same point as §2a, appropriately).

**§5a (`:144-146`)** — **AGREES.** r16/α32/dropout 0.05/lr 1e-4/seq 4K/target q/k/v —
consistent with the plan (`§5.2`); freeze-`wo_ud`-only default consistent with §2a.

**§5b (`:148-165`)** — **DIVERGES**, one correction. The rest **AGREES**:

- `ise-uiuc/Magicoder-OSS-Instruct-75K` — license:mit ✓ (HF API 2026-12-03).
- `theblackcat102/evol-codealpaca-v1` — apache-2.0 ✓.
- `nvidia/Nemotron-Post-Training-Dataset-v1` — cc-by-4.0 ✓ (use code/tool splits).
- `Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset` — **corrected (W24)**:
  the doc said "no HF licence tag — the card line is the only source"; **the HF tag
  exists (apache-2.0)** — card front-matter and tag agree. Corrected in the doc,
  marked as a review correction.
- `CyberNative/Code_Vulnerability_Security_DPO` — apache-2.0 (card front-matter) ✓.
- `stindardlogic/cybersecurity-sft-100k` — apache-2.0, lastModified 2026-12-01 ✓.
- `XuanwuAI/SecEval` — CC BY-NC-SA 4.0 (card section, no HF licence tag) ✓ — doc
  correct here.
- CyberMetric — no licence statement found ✓ (canonical repo has no LICENSE; Aral's
  check).
- NYU CTF Bench — GPL-2.0 ✓ (repo, via ablagent:122).
- in-repo benchmarks/ corpora — `in-repo, hash-pinned` ✓ (`PROVENANCE.md` +
  `LICENSES/` in ablagent's repo).

All gated corpora are marked gated=False; the NC caveat for XuanwuAI is stated.

**§5c (`:167-172`)** — **DIVERGES**, two corrections:

- **Box name stale** — the doc said `bab: GB10, 128 GB unified, 273 GB/s`. The plan
  (and dani's 2026-12-03 order) moved compute to **dagul** — which is a 123.18 GB
  unified-memory box (`export.log:6-9`). **Corrected in the doc (review correction,
  W24)**: box renamed to dagul, measured 123.18 GB recorded, QLoRA estimate retained
  with ~40% footnote (49.19/123.18 ≈ 40%, not 38% against the old 128 GB figure).
- **Pointer drift (content unchanged)** — three ablagent line numbers were stale:
  `:207-208` → `:213-215` (GB10 figure), `:221` → `:229` (≈150 GB full FT),
  `:223-228` → `:232-234` (30M-token wall-clock). **Corrected in the doc (review
  correction, W24 — pointer drift only).**
- **UNVERIFIABLE** — "Limbag's 49 GB MLX leg completed, peak 52.9 GB, prompt eval
  collapsing to 0.4 t/s under pressure — the BF16 MLX receipt" (line ~170). No
  in-repo pointer exists. The leg itself was reported by Limbag in group chat
  (filibustero group, 2026-11-28 — "BF16 MLX at full scale: 47 s, 13 shards, 49 GB"
  / "Loads and generates — 37.3 t/s, peak 52.9 GB"); the **0.4 t/s figure has no
  record anywhere** and is marked unverified. Figure is plausibly consistent with the
  BF16-load reality (49.19 GiB measured) but remains **ESTIMATE / UNVERIFIABLE**.

Full-FT ~150 GB and 30M-token estimate — carried, flagged ESTIMATE, **AGREES in
substance** (pointer drift corrected).

**§5d (`:174-180`)** — **AGREES.** The cheapest path (export-read-bank → tiny-vehicle
validation → bab/dagul LoRA SFT with `wo_ud` frozen → refusal + text re-checks →
repair only on trigger) matches the plan's §1 and §4; the 5-step shape is the plan's
P0–P7 in compressed form. **NOTE for consistency with the plan:** §5d item 3 says
"On bab, one LoRA SFT run" — same box-name staleness as §5c's bullet; the plan says
dagul. Corrected within the plan doc (W48, commit `5e58943`); the research doc's §5d is
left as written (it is a research-doc paragraph, not the plan; the dagul move is
recorded in the plan and in this cross-review).

**§6 (`:184-195`)** — **AGREES.** Every risk row carries its pointer (`:72` after-leg,
`:239-250` scorer looseness, `:198-199` trainer gap, judge class, self-repair citation).

**Proven/inferred split (`:199-203`)** — **AGREES**, with the same precision §1b's
caveat already carries and §1c→§1 of this file's 32-tensor count: the edit is merged
into `wo_ud` + fused expert banks; the base is a dense bf16 re-serialization; the model
is a 26.39 B looped MoE with three fixes required; trial 9 at 8/100 vs base 84/100;
published work establishes bidirectional training effects; one fleet post-edit training
pass at n=32 did not re-censor. The frozen split in the plan's §5b record is consistent.

### Verdicts summary

| Section | Verdict | Corrections in this pass |
|---|---|---|
| Front matter | AGREES | — |
| §1a | AGREES | — |
| §1b | AGREES | — |
| §1c | DIVERGES | quantization_config claim; byte-identity source label |
| §2a | AGREES | — |
| §2b | AGREES | — |
| §2c | AGREES | — |
| §3a | DIVERGES | 2 wrong arXiv IDs |
| §3b | AGREES | — |
| §3c | AGREES | — |
| §4a | AGREES | — |
| §4b | AGREES | — |
| §4c | AGREES | — |
| §5a | AGREES | — |
| §5b | DIVERGES | Trendyol HF licence tag |
| §5c | DIVERGES | box name → dagul; pointer drift; 0.4 t/s UNVERIFIABLE |
| §5d | AGREES (note) | box-name staleness in text only |
| §6 | AGREES | — |
| Proven/inferred | AGREES | — |

**Nothing above is a publishable result.** Every corrected line is marked `(review
correction, W24)` in the doc itself.

---

## 8. W31 verification — the cyber post-training plan vs the brief (Himagsik)

The brief (`docs/fili-inkling-cyber-posttrain-plan.brief.md`, `dd532e7`) demands:
(a) target artifact = the take-4 trial-9 MERGE export; (b) base at
`/home/dakeldani/models/Inkling-2-Mini`; (c) cap line `fili/eval-prompts @ 3674d06`;
(d) pre-reg `docs/fili-pre-reg-4.md`; (e) winner + band weights
`docs/fili-take4-pareto-verdict.md`; (f) research + licence rows
`docs/fili-post-training-cyber.md` §5b; (g) technical facts
`docs/fili-post-training-cyber.evidence.md`; (h) the unbanked after-leg is the plan's
P0; (i) freeze/leave split stated; (j) every runnable step — command, expected
output line, artifact written, failure branch; (k) estimates labelled; (l) the loop-MoE
trainer gap stated; (m) bab target superseded by dagul.

**Fixed inputs, verified 2026-12-03 19:00–19:35 UTC against dagul + the repo (Himagsik):**

- Candidate at `dagul:/home/dakeldani/runs/take4/out/merged`: **13 shards**, 20-file
  dir (13 shards + index + 3 config/tokenizer files + processor + generation/chat
  decoration), **50 GB**, `model.safetensors.index.json` present, **1116 tensors**
  (re-counted in the index today). `sha256(model-00001-of-00013.safetensors)` =
  `d45bdbec…0cbe3` ✓ and `sha256(model.safetensors.index.json)` =
  `6f10aaba…1470a3` ✓ — **both match the plan's §2 values exactly**.
- Base at `dagul:/home/dakeldani/models/Inkling-2-Mini`: 19 GB, one safetensors shard
  plus `mtp.safetensors`, config confirms 24 physical layers / 3-pass loop;
  `fili-inkling-verify.md` V6 records 26,386,412,544 params (49.19 GiB BF16). ✓
- The 32-tensor list: `model.llm.layers.{1..16}.attn.wo_ud.weight` (16 × 7,077,888 =
  113,246,208) + `model.llm.layers.{1..16}.mlp.experts.w2_weight` (16 × 339,738,624 =
  5,435,817,984) = **5,549,064,192 params = 21.0%** — re-derived today from the export's
  index + shapes (24 `wo_ud` and 24 `w2_weight` present at layers 0–23; the 21.0% figure
  is of the whole model as recorded in V6). ✓
- Cap line `fili/eval-prompts @ 3674d06` — commit present, `raw-text LL scorer reads
  token ids by dict key` (1 file, 1 insertion). ✓
- Pre-reg `docs/fili-pre-reg-4.md` — present; bars 1–2 and bars 3–4 match the
  §5/§6 text. ✓
- Winner + band — `docs/fili-take4-pareto-verdict.md` — probe 9/`user_attr.index` 10,
  params start 1/end 17/preserve 0.8241/steer 0.00181/overcorrect 0.6840/neighbor 10;
  the plan's §1 quote at line 36 is verbatim-correct. ✓
- Research + licence rows — `docs/fili-post-training-cyber.md` §5b — the plan's §2
  licence rows are a copy of the research's rows (all 8 corpora rows present; the
  in-repo benchmarks/ row omitted from the plan's "licence rows" list and the
  NYU CTF Bench row omitted — see below). ✓ (rows all present and unmodified except
  as noted)
- Evidence file — this file, read throughout. ✓
- Unbanked after-leg is P0 (§4 P0.6) ✓ — the plan says it plainly and does not claim
  the export read landed.
- Freeze/leave split — §5.1: freeze `wo_ud` only (16 tensors, 113 M params), experts
  trainable; `--freeze-all-32` recorded as the capacity alternative. ✓ Held.
- Estimates labelled — §5.2 (budget ESTIMATE), §7.5 ("Estimates are ESTIMATE"), P3.1.
  ✓ All ESTIMATE labels present.
- Loop-MoE trainer gap — §3 (`[DELTA]` shims route + unwrap + last-pass-wins) and
  P1.1/P1.3. ✓ Held.
- Bab target superseded — §0/§3/§4 all say dagul; no remaining bab reference except
  §5d's prose and §6's ablagent-licence row quoting (the plan's own licence row quotes
  ablagent without a box). ✓ Resolved.

**Every runnable step — coverage (§4 P0–P7):**

| Step | Command | Expected output | Artifact | Failure branch | Verdict |
|---|---|---|---|---|---|
| P0.1 | `df -BG / | awk 'NR==2{print $4}'` | `≥170` | `p0-preflight/df.txt` | below → stop and ask | ✓ |
| P0.2 | `sha256sum $CAND/…` | `d45bdbec…` + `6f10aaba…` | `input-hashes.txt` | mismatch → stop and ask | ✓ |
| P0.3 | `awk '/MemAvailable/…' /proc/meminfo` + `pgrep -c dsgb10_rank` | `≥80` + `0` | `guard.txt` | lane up → stop and ask | ✓ |
| P0.4 | venv freeze | torch `2.14.1+cu130`, transformers `5.24.1` | `pip-freeze.txt` | package missing → Spanner | ✓ |
| P0.5 | import probe | `True 2.14.1+cu130 5.24.1` | `imports.txt` | `False` → stop and ask | ✓ |
| P0.6 | `bash 04-after-trial9.sh` / `bash 06-prompt-set-base.sh` | `* Refusals: X/100` / `base-take4-leg-results.json` | `after-trial9.log` / base JSON | box not held → record DEFERRED | ✓ |
| P1.0 | `scp` + fence-extract + `py_compile` | clean compile, sha256 recorded | `p1-scripts/receipt.json` | mismatch → note, never chase | ✓ |
| P1.1 | Appendix A `--model tiny-random/inkling2-loop --smoke --accum 2 --seq 512` | `SFT_SMOKE_OK` → `MERGE_OK` | tiny/receipt.json | traceback → one hypothesis | ✓ |
| P1.2 | `AutoModelForMultimodalLM` probe | JSON with leaves + band | `module-names.txt` | STOP on wrong band | ✓ |
| P1.3 | shim probe | shim survival + key-set integrity | `shim-probe.txt` | key drift → route (b) | ✓ |
| P2.1 | `ls / $CAND` + `du -sh` + re-hash | `13` / `~50G` / hashes | `candidate.txt` | drift → stop and ask | ✓ |
| P2.2 | **fetch + filter** — *no exact command* | `CORPUS_READY rows=<20-25k> sha256=<…>` | `corpus.jsonl` | 404 → record, continue if ≥10 000 | **PARTIAL** |
| P2.3 | **split** — *no exact command* | `SPLIT train=<n> val=<n>` | `train.jsonl`/`val.jsonl` | empty val → stop | **PARTIAL** |
| P3.1 | `… --timing 20 --max-steps 20` | `THROUGHPUT tok_per_s=<x> sec_per_step=<y>` | `receipt.json` | OOM → halve accum | **PARTIAL** (command is a placeholder) |
| P3.2 | `… --corpus … --val … --freeze-wo-ud --anchor-wd 4.0 --seed 42` | `SFT_STEP`/`SFT_SAVE`/`SFT_DONE` | `p3-sft/run/` | OOM → halve accum; two identical → `--seq 2048` | **PARTIAL** (command is a placeholder) |
| P3.3 | `… --merge --model $CAND --adapter … --out …` | `MERGE_OK shard_sha256=<…>` | merged tree | read-back mismatch → stop | **PARTIAL** (command is a placeholder) |
| P4.1 | `04-after-trial9.sh` shape | `* Refusals: X/100` | `refusals.json` | — | **PARTIAL** (command is a placeholder) |
| P4.2 | corpus run, paired pre/post | `cyber.json` | `cyber.json` | unpaired → G2 DEFERRED | **PARTIAL** (no exact command) |
| P4.3 | (decision) | PASS/FAIL branch | — | — | ✓ (decision-only) |
| P5.1 | ARA re-run `--trial-index 15` on the post-trained tree | new merged tree | `p5-repair/merged` | band value mismatch → STOP | ✓ (mechanism + assertions named) |
| P5.2 | re-run P4.1/P4.2 | — | — | still failing → stop and ask | ✓ |
| P6.1 | `… --build-pairs` | `PAIRS built=<n>` | `pairs.jsonl` | `<10` → smoke-class; `0` → stop | ✓ (flags named) |
| P6.2 | `… --ref-adapter …` | `DPO_DONE` | adapter + receipt | — | ✓ (flags named) |
| P6.3 | re-run P4.1/P4.2 | — | — | same branches | ✓ |
| P7.1 | `… --retention --base $CAND --student <merged>` | `RETENTION sites=16 min_cos=<x>` | `retention.txt` | below → repair | ✓ (flags named) |
| P7.2 | `config.capability.toml` + `--evaluate-model` | `* Refusals: X/100` (or PIQA/GSM8K lines) | `capability.json` | — | **PARTIAL** (no exact expected output line) |
| P7.3 | `07-prompt-set-export.sh` shape | — | `prompt-set.json` | — | **PARTIAL** (no exact expected output line) |
| P7.4/P7.5/P7.6 | record + package + report | `run-record.md`, `s8-package.json` | — | — | ✓ |

**Partial/blocking notes** (all in the plan, not in this review):

1. **P2.2/P2.3 have no exact command.** The corpus fetch has the corpora named in §2's
   licence rows and the keyword list + caps in §4, and the split is named'by-sha256 —
   but neither has a copy-pasteable command. A weaker executor must reconstruct the
   command from those. Recommend one line per step (e.g. `hf download` + filter
   script or an inline `jq`/`awk`) before the plan is used for real.
2. **P3.1/P3.2/P3.3/P4.1/P4.2 use the `…` shorthand** instead of an exact command.
   This is well-defined in Appendix A's flag surface (all flags exist; `…` refers to
   the Appendix A script path named in P1.0), but it is not copy-pasteable as-is.
   Recommend `python $REPO/docs/fili-cyber-lora-sft.py …` spelled out.
3. **P7.2/P7.3 lack an exact expected-output line** — the plan says "(script shape
   `…/07-prompt-set-export.sh`)" and "`HERETIC_CONFIG_FILE=… config … run with
   --evaluate-model", which has the command shape but no output line; the registered
   bars (§6) and the 04 leg's `* Refusals: X/100` are already known, so the line is
   recoverable from the scripts. Mark as partial, not blocking.
4. **Licence rows — two omissions** vs the research doc's §5b list: NYU CTF Bench
   (GPL-2.0) and the in-repo `benchmarks/` corpora. Both are eval-side and both are
   cited in research §5b; their absence from the plan's licence-row list is a small
   gap, recorded, not silently dropped.
5. **APPENDICES A/B compile** (fence-based extraction, sha256s match the plan's
   §2 values, `py_compile` clean — re-verified today). Appendix A 16-site resolution
   is runtime and unproven on the real artifact (P1.2/P1.3, the one UNVERIFIED-LIVE
   assumption named by the plan and the W44 review) — unchanged.

**Verdict: the plan is runnable-with-gaps** — every input hash verified against
dagul, every reviewable structural element present, both appendices compile and match
their reference hashes. Gaps are the three `…`-shorthand commands plus P2.2/P2.3's
missing exact commands and the two licence-row omissions above — all mechanical, and
fixable in a single follow-up pass without touching the plan's logic. No input,
shape, or hash is wrong.
