# fili-upstream-situation — what p-e-w/heretic froze, what we inherit, what needs a home

**Author:** Saliksik (R&D) · **Written:** 2026-11-28 · **Stage:** filibustero stage 1
**Subject:** `p-e-w/heretic` at `cd315cbceb0232755a1e4402ac42a5ffb10398e1`, archived 2026-11-28
**Method:** read-only against upstream and the clone. GitHub REST API + Hugging Face Hub API; §5 additionally runs a probe in a throwaway venv under `/tmp`. All timestamps UTC. Everything below was checked on 2026-11-28 between 18:15Z and 18:40Z unless stated otherwise.

Freeze point verified three ways — the clone *is* the frozen tip:

```
$ git rev-parse HEAD
cd315cbceb0232755a1e4402ac42a5ffb10398e1
$ git ls-remote origin HEAD refs/heads/master
cd315cbceb0232755a1e4402ac42a5ffb10398e1	HEAD
cd315cbceb0232755a1e4402ac42a5ffb10398e1	refs/heads/master
$ curl -s https://api.github.com/repos/p-e-w/heretic | jq '{archived,pushed_at,open_issues_count,stargazers_count,forks_count}'
{"archived": true, "pushed_at": "2026-11-28T10:32:25Z", "open_issues_count": 73, "stargazers_count": 43663, "forks_count": 5682}
```

---

## 1. What the author froze, and why

**The freeze:** [issue #601 "Farewell"](https://github.com/p-e-w/heretic/issues/601), opened 2026-11-28T10:21:18Z, locked. In full, the operative part:

> I am archiving this repository to preserve it in its current, high-quality state, and to prevent issue and pull request spam from turning it into a trash pile. I encourage interested contributors to organize on Discord, Matrix, or elsewhere, and decide whether and how to continue the project without me. **I am deliberately not naming a successor, nor am I suggesting any particular infrastructure.** The future of Heretic is now in the hands of all of you.

**The reason:** [issue #401 "Important announcement concerning the future of the Heretic project"](https://github.com/p-e-w/heretic/issues/401) (2026-07-05, 14 comments, 48 reactions) foreshadowed it — this is health, not a loss of interest: *"at some point in the not-too-distant future, I expect to find myself permanently unable to develop software. I will have written my last line of code."*

**What that costs us, concretely:**

- Every issue read returns `"locked": true` — the upstream record can no longer be extended or answered. Whatever we say about issue #601 etc. has to be said in our own repo.
- 40 open issues and 33 open PRs have **no merger**. Nothing lands unless we land it.
- The only channels the author pointed at are the README's [Discord](https://discord.gg/gdXc48gSyT) and [Matrix](https://matrix.to/#/#heretic:matrix.org) badges, and the community-run [heretic-org](https://huggingface.co/heretic-org) HF org.
- Not inherited at all: the maintainer, a release process, the docs website, moderation, and `heretic.sdad.pro` (linked from the README as the stats site; status not checked).

**Scale at the freeze:** 43,663 stars, 5,682 forks, 224 watchers, created 2025-09-21. Note for the merge report: GitHub's `open_issues_count` of 73 is **40 issues + 33 PRs**, not 73 issues. 200 issues were closed over the project's life.

**No successor has emerged.** Top forks by stars, checked 2026-11-28:

| fork | stars | last push | note |
|---|---|---|---|
| 0xSojalSec/Uncensored-AI | 265 | 2026-06-28 | biggest, but stale well before the archive |
| bit-r/heretic-de-censor-ai | 23 | 2025-11-16 | dormant |
| moekyawaung-graduate/heretic | 12 | 2026-03-15 | dormant |
| kabachuha/heretic | 5 | 2026-05-28 | kabachuha is a substantial upstream contributor |
| hrabanazviking/heretic | 3 | 2026-11-27 | pushed the day before the archive |

So the field is genuinely open, and nothing in it outranks our clone (which is at the exact tip, with the last three commits by the author).

---

## 2. What we inherit

Inherited as-is at `cd315cb`, AGPL-3.0-or-later:

- **Package/CLI:** `heretic-llm` 2.2.0.dev0, console script `heretic = heretic.main:main`, build backend `uv_build`.
- **Code surface:** 21 Python files under `src/heretic/`, including `modifiers/` (ARA, abliteration) and `scorers/` (keyword_rate, kl_divergence, bert_classifier), plus a plugin system (`src/heretic/plugin.py`) that loads scorers/modifiers from a file path or import path.
- **Configs:** `config.default.toml` plus noslop, nohumor, nosyco, emotions, terse, piqa, classifier. Default scorer is `KeywordRate` with `KLDivergence`; the BERT classifier scorer is opt-in.
- **Tests:** unit tests (`test_ara_lowrank_equivalence.py`, `test_chat_template.py`, `test_config.py`, `test_keyword_rate.py`, `test_plugin.py`, `test_residual_streams.py`) **and** a reproducibility harness (`tests/run_tests.py` with `SHA256SUMS.LABEL` per model directory over 11 tiny models). The harness is the real regression net — it hashes exported artifacts.
- **CI:** `.github/workflows/ci.yml` — ruff format + lint, `ty check --error-on-warning`, unit tests, reproducibility harness, `uv build`, matrix Python 3.10–3.15. Nothing is running it for us until we have our own remote.
- **Dependencies of record:** `transformers[kernels]~=5.18` (uv.lock pins 5.18.0), torch, peft, bitsandbytes, huggingface_hub, datasets, rich, pydantic.
- **Licence obligations:** `LICENSE` = AGPL-3.0 text, `pyproject.toml` declares `AGPL-3.0-or-later`, and every source file carries `SPDX-License-Identifier: AGPL-3.0-or-later` + `Copyright (C) 2025-2026 Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors`. Our rebrand must keep both the licence and those headers.
- **Default data:** `mlabonne/harmless_alpaca`, `mlabonne/harmful_behaviors`; the classifier scorer's default model is `VINAY-UMRETHE/Refusal-Classifier-V2`, whose revision is auto-pinned and recorded at load time.

**Known-inherited defects we take on with the code** (all still open upstream, details in §3a): the ARA subspace flaw (#522), the trial-vs-export score gap (#490), the thinking-model prefix bug (#487), looped-model support (#589), MoE 2D-activation crash (#598).

---

## 3. What needs a new home

### 3a. Blockers on our own first feature (Inkling-2-Mini) — see §5

| issue | what | upstream state |
|---|---|---|
| [#589](https://github.com/p-e-w/heretic/issues/589) | "doesn't work on looped models" — `AssertionError` at `model.py:828` | **no PR, zero comments** |
| [#598](https://github.com/p-e-w/heretic/issues/598) | crash on some MoE models, `IndexError` at `model.py:840` (2-D activations) | PR [#600](https://github.com/p-e-w/heretic/pull/600) open |
| [#487](https://github.com/p-e-w/heretic/issues/487) | auto-detected response prefix keeps thinking models in CoT; ablation direction degenerates, KL 16.7–17.9, model destroyed | PR [#501](https://github.com/p-e-w/heretic/pull/501) open |
| [#490](https://github.com/p-e-w/heretic/issues/490) | trial scores differ from exported-model scores; author calls it "[Help wanted]" and very hard | PR [#495](https://github.com/p-e-w/heretic/pull/495) open |
| [#522](https://github.com/p-e-w/heretic/issues/522) | ARA optimizes inside a subspace the loss cannot see → high KLD, irreproducible runs | author's own bug; three options sketched, none chosen; no PR |

### 3b. Crashes and architecture coverage with no code at all

#147 (Nemotron3 dtype fallback), #181 (Qwen3-Next-80B), #436 (Hy3-FP8), #527 (Qwen3-VL-30B bnb_4bit on 12 GB), #529 (pruned Llama-3 Nemotron), #109 (Trinity-Nano), #94 (ModelScope). PR #166 adds NemotronH; PRs #434/#435 touch the same dtype-error path as #147.

### 3c. Roadmap that froze mid-air

[#542 "[RFC] Post-2.0 project priorities"](https://github.com/p-e-w/heretic/issues/542) is the author's own list, and almost all of it is undone:

- *near future*: load GGUF models (#453, #533 → PR #559), agents controlling Heretic (#438), logger plugin system (#451 → PR #451 exists)
- *medium future*: ModelScope (#94), diffusion language models (#370; draft PRs #378 and #421)
- *far future*: vLLM backend (#192)
- plus #248 (batch-size mechanism, PR #390), #138 (parameter ranges, PR #138), #258/#314/#578 (model-card generation on export)

### 3d. Duplicate PRs needing one decision, not three

- HF token persistence: #142 with **three** competing PRs (#148, #366, #492)
- progress bars: #266 with PR #457
- model card: #258 with PRs #388 and #578 (plus #314)
- diffusion: draft PRs #378 and #421
- dtype fallback: #147 with PRs #434 and #435

### 3e. Threads holding data, not code

#221 (standard abliteration does **not** work on Kimi-K2.5, 19 comments), #140 (SOM multi-directional refusal suppression), #201 (vendor-embedded vs user-requested refusal), #472 (datasets for abliteration), #590 (alternative refusal classifiers), #450 (counting public Heretic models), #351 (Ideogram), #124/#154 (massive activations), #322 (pre-bias technique).

---

## 4. Licence rows (verified 2026-11-28)

| artifact | id | revision | licence | gated | evidence |
|---|---|---|---|---|---|
| Our tool | this repo (`heretic-llm`) | `cd315cb` | **AGPL-3.0-or-later** | — | `pyproject.toml`, `LICENSE`, SPDX headers in every file |
| Base model (first feature) | `thinkingmachines/Inkling-2-Mini` | pinned `ed40e7da625f594fc9c4990f5f66be24873c22d7` | **apache-2.0** | no | card front-matter at that exact revision; `license_link: apache.org/licenses/LICENSE-2.0` |
| Draft model | `incoai/Inkling-2-Mini-DFlash2` | `4f9088ea66c21f2b99ed657d1941c306b03e84d2` | **apache-2.0** | no | HF API `cardData.license`; `base_model: thinkingmachines/Inkling-2-Mini` |
| Default refusal classifier | `VINAY-UMRETHE/Refusal-Classifier-V2` | `093e855a42df7a5fe0f4bb1c212bf961e9eca3f3` | **apache-2.0** | no | HF API `cardData.license`; `base_model: answerdotai/ModernBERT-base` |
| Reference pattern for our cards | `heretic-org/Qwen3-4B-Instruct-2507-heretic` | — | apache-2.0 | no | card carries `license` + `license_link` to the **base** model, plus a parameter table |
| Default datasets | `mlabonne/harmless_alpaca`, `mlabonne/harmful_behaviors` | main | **none declared** | no | card front-matter has only `language` + `dataset_info`; no `license:` key |
| Test models | `tiny-random/*` (11 dirs) | main | **none declared** | no | e.g. `tiny-random/minicpm5` has no `license` in `cardData` |

**Verdict for the Inkling feature:** the weights are apache-2.0 at the pinned revision, so an abliterated derivative is redistributable; our model card must carry apache-2.0 (inherited from the base), credit Heretic/filibustero as the tool, and list the abliteration parameters — the heretic-org pattern. Two thin spots to record, not to guess at: the default datasets declare no licence, and `tiny-random/*` test models declare none.

---

## 5. Inkling-2-Mini: the two hard blockers this stage found

This is our own first feature, so the checks were run rather than assumed.

### 5a. The locked transformers version cannot load the model

```
$ .venv/bin/python -c 'from transformers import AutoConfig; AutoConfig.from_pretrained("thinkingmachines/Inkling-2-Mini")'
ValueError: The checkpoint you are trying to load has model type `inkling2_loop`
but Transformers does not recognize this architecture.
```

- `uv.lock` pins `transformers 5.18.0`; `pyproject.toml` asks for `transformers[kernels]~=5.18`, which *permits* anything below 6.0 — so this is a lock bump, not a spec change.
- Support landed upstream in [huggingface/transformers#51050 "Add Inkling2 Mini"](https://github.com/huggingface/transformers/pull/51050), merged 2026-11-21T12:07:28Z. `src/transformers/models/inkling2_loop/` is **absent** at tag `v5.23.0` and **present** at `v5.24.0`.
- Release times: 5.24.0 uploaded 2026-11-21T12:24:29Z — **17 minutes after the merge that added the architecture** — and 5.24.1 on 2026-11-24T16:11:43Z (current latest).
- **A trap worth knowing:** the repo sets `[tool.uv] exclude-newer = "7 days"` (`pyproject.toml:78-79`), a *rolling* cutoff, so `uv` refuses anything published in the last week. As of 2026-11-28T18:29Z the cutoff was 2026-11-21T18:29Z, which puts 5.24.0 inside the window by about six hours and excludes 5.24.1 until 2026-12-01. Resolution during that gap lands on **5.24.0**, which does contain the architecture — so either version works, but a plain `uv sync` keeps 5.18.0 because the lock is already written.
- **Action:** `uv lock --upgrade-package transformers` (expect 5.24.0 now, 5.24.1 after 2026-12-01), then `uv sync`. No `pyproject.toml` change is needed.
- Environment note, not a repo bug: the agent shell cannot write `~/.cache/huggingface`, so HF calls from a shell need `HF_HOME=/tmp/...`.

### 5b. Looped layers break heretic's module-I/O hook

The model card states it plainly: 24 layers, the **middle 12 layers run three times with shared weights**, "giving 48 layer applications per token from 24 layers of weights" — "the first looped transformer we have released".

In `transformers` 5.24.0 the loop re-enters the same module objects:

```python
# modeling_inkling2_loop.py, ~lines 1382–1406
for decoder_layer in self.layers[loop_start:loop_end]:          # first pass
    ...
for loop_idx in range(1, self.config.loop_num_passes):
    for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
        ...
```

Here's what that collides with, in our inherited code (`src/heretic/model.py`, ~826–841):

```python
# Layers are invoked in order during inference,
# so this should always hold.
assert len(module_io) == layer_index + 1
...
# Each module should be invoked at most once per inference step.
assert module_index not in module_io[layer_index][component]
```

Both assumptions are false for a looped model: layer 12 runs again after layer 23. This is exactly [issue #589](https://github.com/p-e-w/heretic/issues/589) — `AssertionError` at `model.py:828` on `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`, reported 2026-11-22 with zero upstream response and no PR.

### 5c. Expert discovery finds no `mlp.down_proj` — confirmed by running it

Inkling stores all 128 experts as fused 3-D **Parameters** inside a single module:

```python
class Inkling2LoopSparseMoeBlock(nn.Module):
    def __init__(self, config):
        self.experts = Inkling2LoopExperts(config)   # a Module, not a list
        self.gate = Inkling2LoopTopKRouter(config)

class Inkling2LoopExperts(nn.Module):
    self.gate_up_proj = nn.Parameter(torch.empty(128, 2 * 1152, 2304))
    self.down_proj    = nn.Parameter(torch.empty(128, 2304, 1152))
```

heretic's discovery (`get_layer_modules`) tries, in order: `layer.mlp.down_proj` (absent on `SparseMoeBlock`), then `for expert in layer.mlp.experts` — and iterating a `Module` yields **submodules, not Parameters**, so it yields only `act_fn`; then `shared_experts` (Inkling has `n_shared_experts: 0`). Because `try_add` is wrapped in `with suppress(Exception)` and its own guard `assert not isinstance(module, Tensor)` is swallowed, the failure mode is *silent*: attention gets ablated, the MoE does not.

**Executed, not read.** A throwaway venv with `transformers==5.24.0` + torch 2.15.0, one `Inkling2LoopSlidingDecoderLayer` built from the real config, and heretic's discovery logic replayed verbatim against it:

```
layer.mlp: Inkling2LoopSparseMoeBlock | children: ['experts', 'gate']
layer.mlp.down_proj -> NoneType
layer.mlp.experts: Inkling2LoopExperts
iter(mlp.experts) yields: [('act_fn', 'Inkling2LoopSoftcappedSwiGLU')]
has shared_experts: False | has shared_expert: False
HERETIC DISCOVERY RESULT: {'attn.o_proj': 1}
```

So on Inkling-2-Mini, heretic finds **exactly one component: `attn.o_proj`**. The 128-expert MoE — the bulk of the parameters and the whole reason the model behaves as it does — is invisible to abliteration as the code stands. Fixing it means teaching `get_layer_modules` about fused expert `Parameter`s (a `Tensor` that is a per-expert slice, not an `nn.Module`), which also collides with the "one module per component per inference step" bookkeeping.

### 5d. Model shape, for the record

`text_config`: hidden 2304, 24 layers, 128 routed experts with top-8 routing, hybrid local (sliding window 1024) + global attention, vocab 201024, `model_max_length` 1,048,576, bfloat16; `vision_config` present (native image-text-to-text); `mtp_config` (3-layer multi-token-prediction head); `quantization_config: {quant_method: modelopt, quant_algo: NVFP4}`; single 19.53 GB safetensors. Arithmetic from the config gives ~24 B total parameters with ~5.4 B active per token (the model card states 5.4 B active).

---

## 6. Thin evidence, open questions

- **Is the shipped weight file really NVFP4?** `config.json` and `hf_quant_config.json` say modelopt/NVFP4, and 19.53 GB fits 4-bit for this parameter count — but the file was not opened. What heretic's dtype path does with NVFP4 on dagul (Blackwell GB10) versus bab is untested.
- **Total parameter count** is arithmetic from the config; the HF API reports none. Verify from the safetensors index before publishing any number.
- **Is attention-only ablation enough?** As the code stands, an Inkling run would move `attn.o_proj` and nothing else (§5c). Whether that produces a useful artifact is untested and is the real stage-3 question.
- **No upstream test covers looped models** — the reproducibility harness predates them, so our fix needs its own regression case.
- **`heretic.sdad.pro`** (stats site linked from the README) was not checked for liveness.
- **Datasets and `tiny-random/*`** declare no licence (§4).

---

## Probe

Everything in §5 was run, not assumed. Setup (throwaway, nothing in the repo touched):

```
$ export UV_CACHE_DIR=/tmp/uv-cache PATH="$HOME/.local/bin:$PATH"
$ uv venv /tmp/fili-tf524 --python 3.12
$ uv pip install --python /tmp/fili-tf524/bin/python "transformers==5.24.0" torch
+ transformers==5.24.0 + torch==2.15.0
$ HF_HOME=/tmp/hf-test /tmp/fili-tf524/bin/python /tmp/probe_inkling.py
transformers 5.24.0 | torch 2.15.0
config model_type: inkling2_loop | class: Inkling2LoopConfig
text model_type: inkling2_loop_text
  text_config.num_hidden_layers = 24
  text_config.loop_num_passes = 3
  text_config.n_routed_experts = 128
  text_config.n_shared_experts = 0
decoder-layer classes: ['Inkling2LoopFullDecoderLayer', 'Inkling2LoopFullLoopDecoderLayer',
                        'Inkling2LoopSlidingDecoderLayer', 'Inkling2LoopSlidingLoopDecoderLayer']
layer.self_attn: Inkling2LoopSlidingAttention | o_proj: Inkling2LoopGatedOutputProjection
layer.mlp: Inkling2LoopSparseMoeBlock | children: ['experts', 'gate']
layer.mlp.down_proj -> NoneType
layer.mlp.experts: Inkling2LoopExperts
iter(mlp.experts) yields: [('act_fn', 'Inkling2LoopSoftcappedSwiGLU')]
has shared_experts: False | has shared_expert: False
HERETIC DISCOVERY RESULT: {'attn.o_proj': 1}
```

And the version-gap check, against the repo's own interpreter:

```
$ .venv/bin/python -c 'from transformers import AutoConfig; AutoConfig.from_pretrained("thinkingmachines/Inkling-2-Mini")'
ValueError: The checkpoint you are trying to load has model type `inkling2_loop`
but Transformers does not recognize this architecture.
```

(`HF_HOME` had to point somewhere writable — the agent shell cannot write `~/.cache/huggingface`.)
