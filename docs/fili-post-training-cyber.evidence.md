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
