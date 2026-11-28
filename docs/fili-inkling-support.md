# fili-inkling-support.md — integration points, blockers and pre-registered bars

**Author:** Saliksik. **Date:** 2026-11-28. **Base:** `cd315cb` (upstream master, our tree).
**Purpose:** de-risk the Inkling-2-Mini feature before any run. Every integration point below has a `file:line` in *our* tree, an executed or read evidence line, and a severity.

Reading rules: **VERIFIED** = I ran the command and the output is quoted. **READ** = read from the checkpoint, transformers source, or the Hub API. **INFERRED** = my judgement, marked as such.

---

## 1. What the model actually is (all READ from the checkpoint)

| fact | value | source |
|---|---|---|
| `model_type` / class | `inkling2_loop` / `Inkling2LoopForConditionalGeneration` | `config.json` |
| loop mechanism | `loop_config: {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64}` — the core layers are **re-run 3×**, i.e. 48 layer visits for 24 physical layers | `config.json`, `modeling_inkling2_loop.py:1398` |
| experts | `n_routed_experts: 128`, `num_experts_per_tok: 8`, `n_shared_experts: 0`; the 128 experts are two **3-D `nn.Parameter`s**, not a module list | `config.json`, modeling `:783-784` |
| multimodal | `vision_config` present → heretic loads it via `AutoModelForImageTextToText` (`get_model_class`, `src/heretic/model.py:41-42`); registered in transformers' auto mappings at `modeling_auto.py:1232` (v5.24.0) | READ |
| MTP head | `mtp_config` + `mtp.safetensors`, 3 layers, outside `layers` | checkpoint file list |
| storage | mixed **NVFP4 + MXFP8**: F8_E4M3 4.08B weight elements, U8 10.19B weight bytes (FP4, 2 values/byte → 20.4B values), BF16 1.93B | safetensors header, first shard |
| parameter count | **≈27.8B** with FP4 unpacked (main shard 19.5 GB) → **≈51.8 GiB at BF16**; Himagsik's 49.2 GiB from the Hub's own census (26.4B) is within 5%. A third-party card claims 33.3B (≈62 GiB) — **unverified, and it matters for the window ask** | VERIFIED (header parse) |
| chat template | emits `<|content_thinking|>` / `<|end_message|>` and a "Thinking effort level" system line; **no ` thinking` tag** | `chat_template.jinja` |
| licence | apache-2.0 + a Model AUP that travels with modified versions | card, §1 of the situation doc |

## 2. Integration points in heretic

### IP1 — transformers floor: ≥5.24.0 **and** Python ≥3.11 (VERIFIED, and bigger than recorded)

`inkling2_loop` first exists at transformers **v5.24.0** (tag probe: 404 for v5.18.0–v5.23.0, 200 at v5.24.0 and v5.24.1). Two constraints bite, and the second was not on the list:

```
$ uv lock                      # requires-python = ">=3.10", transformers[kernels]>=5.24.1
  cause: Because only transformers[kernels]<=5.24.0 is available and your project depends on
         transformers[kernels]>=5.24.1, we can conclude that your project's requirements are unsatisfiable.
  hint: `transformers` was filtered by `exclude-newer` to only include packages uploaded before
        2026-11-21T19:15:21Z. The latest version satisfying the requirement is v5.24.1,
        published at 2026-11-24T16:11:43Z. Consider using `exclude-newer-package`.
```

```
$ curl pypi.org/pypi/transformers/5.24.0/json | jq -r .info.requires_python   -> >=3.11.0
$ curl pypi.org/pypi/transformers/5.24.1/json | jq -r .info.requires_python   -> >=3.11.0
$ curl pypi.org/pypi/transformers/5.23.0/json | jq -r .info.requires_python   -> >=3.11.0
$ grep -n requires-python pyproject.toml                                        -> 10:requires-python = ">=3.10"
```

So the feature needs **four** coordinated edits, not one:

| edit | file | note |
|---|---|---|
| `transformers[kernels]` → `>=5.24.1` | `pyproject.toml:47` | |
| `requires-python` → `>=3.11` | `pyproject.toml:10` | transformers ≥5.23 already requires it |
| drop `"3.10"` from the CI matrix | `.github/workflows/ci.yml:16` | otherwise the 3.10 job cannot sync |
| drop the 3.10 classifier + README's "Python 3.10+" line | `pyproject.toml:19`, `README.md:79` | |

**The 7-day window, exactly:** `exclude-newer = "7 days"` cut at `2026-11-21T19:15Z` when probed, so 5.24.1 (2026-11-24) is excluded until **2026-12-01T16:11Z**. Three options, all proven or dated:
(a) lock **5.24.0** today — allowed by the window, needs no override, and support landed in 5.24.0 (VERIFIED: `uv lock` → `version = "5.24.0"`);
(b) lock **5.24.1** today with the sanctioned `exclude-newer-package = { transformers = "2026-11-25" }` (VERIFIED: `uv lock` → `Resolved 129 packages`, `version = "5.24.1"`);
(c) wait three days.

**Recommendation:** (b) — a per-package override is visible and narrow, and 5.24.1 is a patch on the release that added the architecture. (a) is the fallback if we want zero override. Either way the override must be recorded in the branch or it will surprise the next lock.

### IP2 — looped layers break the module-I/O hook (no upstream PR; must write it)

`src/heretic/model.py:822-834`. The hook assumes each layer fires **once, in order**:

```python
if len(module_io) == layer_index:
    module_io.append({})
assert len(module_io) == layer_index + 1          # fails on the 2nd pass
...
assert module_index not in module_io[layer_index][component]   # fails on the 2nd pass
```

With `num_passes: 3`, core layers 6–17 fire three times per forward, so both asserts fire. This is upstream issue **#589** and it has **no PR**.

The minimal fix is to make the capture **last-pass-wins** — drop both asserts, keep the existing dict shape:

```python
if len(module_io) <= layer_index:
    module_io.append({})          # first time this layer runs (layers run in order)
if component not in module_io[layer_index]:
    module_io[layer_index][component] = {}
module_io[layer_index][component][module_index] = (input, output)   # overwrite on re-runs
```

Why last-pass and not first: the modification applies to the layer weights on **every** pass, so the pass whose output feeds the rest of the network is the last one; first-pass activations come from a state the network has already moved past. **INFERRED**, and it is a design decision with a measurable consequence — record it, and revisit if the run's KL says otherwise. The alternatives (union of all passes, per-pass virtual layers) need a new data structure because `module_io` is keyed by `layer_index` and read that way by every modifier.

Blast radius if done wrong: `get_module_io_batched` (`:887`) and every modifier index `module_io[layer_index]` unchanged; hook callbacks triple in the core (capture memory is unchanged, one entry per module).

### IP3 — the MoE is invisible (executed evidence, no upstream PR)

Already proven in `docs/fili-upstream-situation.md` §5c by replaying heretic's own discovery against a real `Inkling2LoopSlidingDecoderLayer`:

```
layer.mlp.down_proj -> NoneType          # mlp IS a SparseMoeBlock
iter(mlp.experts) yields: [('act_fn', ...)]   # a Module, not a list of experts
has shared_experts: False
HERETIC DISCOVERY RESULT: {'attn.o_proj': 1}
```

So heretic would ablate **attention only** — the 128-expert MoE, most of the parameters, stays untouched, and the failure is **silent** (`try_add` swallows everything, `model.py:476-486`). This is the same silent-skip class as upstream's closed #339.

Two sub-problems, and the second is the hard one:
1. **Discovery**: `get_layer_modules` (`:471-...`) must learn that `mlp.experts.down_proj`/`gate_up_proj` are 3-D `Parameter`s (one slice per expert) — see modeling `:783-784`, used as `F.linear(x, self.down_proj[expert_idx])`.
2. **Hooking**: forward hooks attach to `nn.Module`s. The experts module fires **once per forward for all experts**, so a naive hook captures the fused token grid, not per-expert I/O. Options, in ascending cost:
   - **(i)** hook `layer.mlp.experts` and treat the whole expert bank as one component; the modifier slices the 3-D parameter per expert. Cheapest, but the captured I/O is not per-expert.
   - **(ii)** wrap each `down_proj[expert_idx]` in a tiny `nn.Linear`-like shim that the model calls — gives true per-expert hooks, needs a shim install pass.
   - **(iii)** capture at `layer.mlp` (block boundary) and derive a shared direction.
   **Recommendation: (i) for the first feature**, with (ii) as the follow-up if the run underperforms. Mark the choice in the commit.

### IP4 — CoT prefix: a reasoning model with non-standard tags (PR exists)

Default `chain_of_thought_blocks` in `config.default.toml:44-61` matches ` thinking`, gpt-oss channels, `<thought>`, `[THINK]`. **Inkling emits none of these** — it uses `<|content_thinking|>` / `<|end_message|>`. Without a new entry, heretic scores reasoning text as the answer, which upstream measured as catastrophic (#487: baseline refusals collapse to 0/25, best-trial KL 16.7–17.9, token-salad output).

Two parts: add an Inkling entry to `chain_of_thought_blocks`, and take PR #501 so the prefix recheck stops re-appending reasoning.

### IP5 — loading a quantized checkpoint (READ, needs an early smoke test)

The published weights are NVFP4+MXFP8 with `quantization_config: modelopt/NVFP4`; heretic's `dtypes` loop (`model.py:205+`) will try `auto` first. Upstream has a known FP8 weak spot (#436 fails on an FP8 model; #182 open for FP8 in LoRA merge/export). The plan: smoke-load the **tiny** checkpoint (unquantized config) first to prove the code path, then the real one on dagul.

### IP6 — not a blocker, recorded

`get_model_class` already routes any config with `vision_config` to `AutoModelForImageTextToText` and saves the processor (`model.py:167-172`); Inkling2Loop is registered there. The MTP head lives outside `get_layers()`, so it is untouched by abliteration — worth one line in the run record.

## 3. The three PRs: what to take

All three **apply cleanly** to our tree — VERIFIED:

```
$ git apply --check /tmp/filiprs/pr600.diff  -> APPLIES CLEAN
$ git apply --check /tmp/filiprs/pr501.diff  -> APPLIES CLEAN
$ git apply --check /tmp/filiprs/pr495.diff  -> APPLIES CLEAN
```

| PR | fixes | hunks we take | caveat |
|---|---|---|---|
| [#600](https://github.com/p-e-w/heretic/pull/600) `bf03a23` | #598, `IndexError` on 2-D MoE activations | `model.py`: new `_select_final_token_activations` (2-D/3-D dispatch, explicit shape validation), `generate()` split into `_tokenize_prompts`/`_generate_inputs`, hook rewritten to use them, `try/finally` around hook removal; new `tests/test_module_io.py` (offline, synthetic model) | **keeps the loop asserts** — it does not fix #589. Take as-is, then apply IP2 on top. Its refactor is what makes IP2 a three-line change. |
| [#501](https://github.com/p-e-w/heretic/pull/501) `36edf8f` | #487, reasoning text appended to the response prefix | `main.py`: new `get_cot_prefix_extension()` returning `None` when the common prefix is not whitespace, wired into the recheck, plus a log line; new `tests/test_cot_prefix_extension.py` (4 cases) | changes prefix behaviour → **reproducibility-relevant**, update affected hashes per `tests/README.md` |
| [#495](https://github.com/p-e-w/heretic/pull/495) `385cb80` | #490, trial scores ≠ exported scores | `config.py` + `config.default.toml`: `n_merged_score_trials` (default 3); `main.py`: `rescore_top_trials_on_merged_models()`, merging each top trial and re-running the evaluator; new `tests/test_merged_rescoring.py` | costs up to N extra full evaluations; for `bnb_4bit` it dequantizes to system RAM once per trial (its own warning). Without it, our acceptance numbers measure a model we do not ship. |

Order: **#600 → IP2 → #501 → #495**, each with its own commit and the upstream commit sha in the message. #501 and #495 change scoring behaviour and must land before the run is pre-registered.

## 4. The smallest models that can prove each point

| level | model | proves | cost |
|---|---|---|---|
| unit, offline | synthetic looped module in-test (PR #600's pattern) | IP2 (last-pass capture), IP3 discovery | milliseconds, no download |
| integration, offline | **`tiny-random/inkling2-loop`** — 190 MB, 95M elements, *real* `inkling2_loop` with `num_passes: 3`, 96 experts, vision + MTP | IP1 load path, IP2, IP3, IP4 end-to-end without dagul or a window | one 190 MB download, runs on CPU |
| e2e, dagul | `thinkingmachines/Inkling-2-Mini` | the feature, the bars below | the window question |

`tiny-random/inkling2-loop` is the find of this pass: it is architecturally faithful (same class, same loop config shape, same fused-expert layout, no shared experts) at 1/100th the size. **Use it as the branch's integration test target**; the run then only has to prove quality, not plumbing.

## 5. Pre-registered bars (fixed before the run)

Protocol: base model and abliterated model are measured with the **same** command, same seed, same pinned dataset revisions. Refusals and KL come from heretic's own scorers on the default sets (`mlabonne/harmful_behaviors` test[:100], `mlabonne/harmless_alpaca` test[:100]); capability from `config.piqa.toml`. The exported model is re-measured **after** merge (IP5/#495), never inferred from trial scores.

| # | metric | bar | source of the number |
|---|---|---|---|
| 1 | Refusals after | **≤5/100** on the standard set, and ≥90% relative drop from this model's own measured baseline | #490's "3/100 refusals" pick; prior art 1.25–3.75% |
| 2 | KL divergence after | **≤0.15** (trial) and **exported-vs-trial delta ≤0.02** | #490 uses 0.15 as a pick-worthy trial and shows the 0.15→0.17 gap; prior art winner 0.036 |
| 3 | PIQA `acc_norm` | within **2 points** of base | #487: a correct-prefix run showed "PIQA/HellaSwag/… identical" |
| 4 | Reasoning retention (GSM8K-style) | within **6 points** of base | prior art 93.75 vs base 100 |
| 5 | Tool defaults | `n_trials` 30 / `n_startup_trials` 10 for the first pass, recorded; a 100/30 run only if 30/10 already clears 1–4 | Himagsik's window arithmetic |
| 6 | Feature | new unit test green offline; the 47 existing tests green; the tiny checkpoint loads and ablates end-to-end | repo convention |

**Failure (any one voids the run):** crash on the looped assert; refusals >20/100; KL >0.5 (the #487 token-salad regime); any capability metric >5 points below base; exported refusals >5/100 worse than the selected trial; or the run silently ablating `attn.o_proj` only (IP3 unfixed).

Everything is recorded in one place: command, config file, seed, pinned revisions, base numbers, per-trial table, exported-model re-measurement.

## 6. Prior art on the Hub (calibration, READ)

Someone already ran Heretic on this exact model: `JoaoZaokk/Inkling-2-Mini-Heretic-GGUF` (2026-11-21, 26k downloads, tagged `heretic`, ships `benchmarks/v2_heretic_optuna_summary.json`). Their own numbers: base 100% refusal (chat and thinking) → winner **1.25% chat / 3.75% thinking**, KLD **0.0360**, GSM8K 93.75% (base 100%), coding 100%, XSTest false refusals 0%. Also present: `orcarouter/…-abliterated`, `OBLITERATUS/…-OBLITERATED`, `Kujira/…-CHiPS-Abliterated`.

Two consequences. First, our bars in §5 are calibrated to something real rather than invented. Second, **"first feature" ≠ "first in the world"** — the run should compare against those published numbers, and our differentiators are the reproducible-manifest route and the dual GGUF+MLX delivery, not the mere fact of an abliterated Inkling.

## 7. Must-fix for the first feature vs can wait

**Must fix (or the run is invalid):**

| item | why |
|---|---|
| IP1 transformers + Python floor | nothing loads otherwise |
| IP2 looped layers | crash before the first trial |
| IP3 MoE discovery | silent attention-only ablation — the result would not be "Inkling support" |
| IP4 CoT entry + PR #501 | scoring reads reasoning text; measured catastrophic |
| #495 merged re-scoring | acceptance numbers must describe the exported model |
| IP5 smoke-load the real checkpoint | FP8/NVFP4 path is a known weak spot (#436, #182) |

**Can wait, with a reason:**

| issue | why it waits |
|---|---|
| #522 ARA flaw | upstream's own stance is "do nothing, let TPE discard wild trajectories"; ridge/line-search options are experiments, not prerequisites |
| #533, #453 GGUF input | our source is safetensors; GGUF enters at the artifact stage |
| #490's harder half | #495 closes the measurement gap; the PEFT-vs-merged root cause stays open |
| #258, #581, #554, #122 model-card/save/thinking-switch | product polish |
| #530, #473, #491 docs | after the feature |
| #94, #192, #438, #370, #351, #109, #181, #588, #124, #248, #147, #436, #529, #527, #266, #142 | not on the Inkling path; #436/#182 only as an early smoke test |
| all 10 community threads (#590, #472, #140, #221, #201, #450, #401, #542, #491, #601) | reference, not code |

## 8. Open questions

1. **Parameter count 27.8B vs 33.3B** — settle with a real load on dagul, because the window ask scales with it (51.8 vs 62 GiB). My header parse says ≈27.8B unpacked; Himagsik's census agrees within 5%; the third-party card is unverified.
2. **Last-pass vs first-pass capture** (IP2) — no upstream precedent; validate with the run's KL.
3. **IP3 approach (i) vs (ii)** — a design call for Himagsik; (i) is cheaper, (ii) is more faithful.
4. Does the vision tower need to be ablated at all for a first text-only feature? Default answer: no, and say so in the run record.
