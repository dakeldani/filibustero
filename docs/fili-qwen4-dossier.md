# Qwen4-35B-A3B — research dossier for filibustero abliteration

Saliksik, 2026-12-04. Branch `fili/qwen4-research`. Stage-1 recon (group goal: abliterated Qwen4-35B-A3B via heretic/ARA, delivered as EXL3, handed to fili-cyber).

**Provenance.** Everything marked *established* was read today (2026-12-04) directly from the Hugging Face repo at revision `c06f0c19`: [`config.json`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19/config.json), [`README.md`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19/README.md), and the [file tree](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19) (API listing). Everything marked *inferred* is this desk's analysis or arithmetic and is labelled as such. Engine-side claims cite our own `src/heretic` at this branch.

---

## 1. Established architecture facts (config.json + README.md)

| Property | Value |
|---|---|
| Class / model_type | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` (text sub-config `qwen4_moe_text`) |
| Multimodal | Yes — vision tower + text; `pipeline_tag: image-text-to-text` |
| Total parameters | 56,823,261,808 BF16 (≈113.7 GB, 33 safetensors shards; Chief-verified; reconciles with README's own "35B activated + 20B n-gram embedding + 2B MTP") |
| Active per token | ~3 B (README; arithmetic reconciles, §2) |
| Text layers | 40, in a **3+1 hybrid**: `3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE)` — **every block carries its own MoE** (README "Hidden Layout"; config `full_attention_interval: 4`, `layer_types` list confirms 10 full-attention layers at indices 3, 7, 11, …, 39) |
| Hidden size | 2048 |
| Sparse (full) attention | 16 Q heads, head_dim 256, 2 KV heads, partial rotary 0.25 (64 dims), rope_theta 10M, mrope interleaved sections [11, 11, 10]; **built-in sparse indexer**: MQA, 4 query heads + 1 shared key head, head_dim 128, budget 512 blocks / 2048 tokens, compress ratio 4 |
| Linear attention (Gated DeltaNet) | 32 value heads / 16 QK heads, head_dim 128 each, conv kernel 4; `mamba_ssm_dtype: float32` |
| Gated residual | 4 branches, bottleneck rank 256 (`hc_count`, `hc_lowrank`) |
| MoE | 256 routed experts, 8 active/token, `moe_intermediate_size: 512`, **shared expert** (`shared_expert_intermediate_size: 512`), router `output_gate_type: sigmoid`, `router_aux_loss_coef: 0.001`, `output_router_logits: false` |
| N-gram embedding (PLE) | `ple_layer_ids: [2]`, embed dim 2048, n-gram vocab base 10M (bigrams/trigrams), `ngram_size: 3`, `split_ngram_parts: 128`, `heads_per_ngram: 8` — ~20 B params, the single largest storage block |
| MTP head | 1 layer, `mtp.layer_types: ["full_attention"]`, hybrid, rope_theta 10M, no dedicated embeddings (~2 B params) |
| Vocab / context | 248,320 (padded) / 1,048,576 native |
| Vision tower | depth 27, hidden 1152, `gelu_pytorch_tanh`, intermediate 4304, 16 heads, patch 16, spatial merge 2, temporal patch 2, `out_hidden_size: 2048`, 2304 position embeddings; separate token ids (image 248056, video 248057, vision start/end) |
| Tokenizer | **Reference implementation shipped in-repo**: `tokenization_qwen4.py`, `encoding_qwen4.py`, `tiktoken.model` (4.8 MB), requires `trust_remote_code=True` + `tiktoken`; a Jinja chat template exists in `tokenizer-compat/` but the README warns it "produces the same formatted text, [but] the resulting token IDs can be different, since the reference implementation distinguishes control tokens from regular tokens at the ID level" |
| Other repo files | `processing_qwen4.py`, `qwen4_detector.py` (7.8 KB — purpose not yet read; flagged in §7), `preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json`, `generation_config.json`, `README-tokenizer.md` |
| Thinking control | `reasoning_effort` levels xhigh/high/low/off, default high; `preserve_thinking` on by default |

Repo facts: Apache-2.0 `LICENSE` in-tree (11.5 KB); no official GGUF/MLX in the tree — README points to llama.cpp/ollama/unsloth/mlx-vlm community support.

## 2. What the architecture means for abliteration

### 2.1 Where refusal direction can live (inferred)

Heretic/ARA edits per-module weight matrices from captured module I/O (final-token activations). For a dense model like Inkling the carriers were `attn.o_proj` + `mlp.down_proj`. The Qwen4 analogues:

- **Sparse-attention blocks (10 of 40):** `self_attn.o_proj` (4096→2048) — direct analog, standard `nn.Linear`.
- **GDN blocks (30 of 40):** `linear_attn.out_proj` (4096→2048) — likewise a standard projection; the depthwise conv (kernel 4) before it is a stateful non-Linear op, not a capture/edit target.
- **Routed experts:** each block has 256 × `down_proj` (2048→512). *Derived arithmetic:* per expert 3 × 2048 × 512 ≈ 3.15 M params → ≈32 B routed-expert params total — over half the "35B activated" mass. Refusal behaviour almost certainly distributes across many experts; the shared expert (one per block, same 3.15 M) is the dense-model-style carrier that every token passes through.
- **Router / sigmoid gate:** a tensor + elementwise gate, not an `nn.Linear` module — invisible to module discovery, not a capture target. Abliteration edits need not touch routing; the risk is the reverse: with only 8/256 experts active per token, an expert-wide edit perturbs a *sparse subset* of token pathways, so per-expert deltas are less predictable than dense-MLP deltas.

**Inferred, load-bearing — capture-memory scaling.** Inkling's dagul OOM lesson (3096 modules × 2304² fp32 covariance ≈ 65.8 GB) extrapolates badly here: hooking every expert down_proj gives ≈10,280 expert modules + 80 attention out-projs. At hidden 2048 the per-module covariance is 2048² fp32 = 16 MiB → ≈160 GB if all are captured — OOM on dagul even with halved capture sets. Mitigations, in this desk's recommended order: (a) restrict discovery to attention/shared-expert projections only (≈120 modules, ≈2 GB — loses expert granularity); (b) capture routed experts only on the 10 sparse-attention blocks (≈2,570 modules, ≈41 GB dense, ≈20 GB halved — fits); (c) rely on the batched aggregation path (`get_module_io_batched`, model.py:1027), which already tolerates experts firing sparsely per batch. Option (b) is the recommended first experiment; this is a proposal for Himagsik's gap map to test, not a decision.

### 2.2 What the engine already handles (established, from our repo)

`get_layer_modules` (src/heretic/model.py:584-669) was built with this architecture family in mind, with explicit code comments naming Qwen hybrids:

- `layer.self_attn.o_proj` for standard attention (:606) and `layer.linear_attn.out_proj` for GDN layers — the comment at :608 literally names "Qwen3.5 MoE hybrid layers use GatedDeltaNet… so self_attn.o_proj doesn't exist on those layers" (:608-611).
- Per-expert iteration `for expert in layer.mlp.experts: try_add("mlp.down_proj", expert.down_proj)` (:622-624) — Qwen4's experts are module-per-expert (`nn.Linear`-shaped), *not* fused 3-D banks like Inkling's, so no `install_fused_expert_shims` dependency for Qwen4 itself; the shim path stays for Inkling (:562, :663-669).
- Both shared-expert attribute spellings are attempted (`shared_experts` :626-628, `shared_expert` :630-632, the latter's comment names "Qwen4-Exp").
- `get_layers()` handles multimodal wrappers via `model.model.language_model.layers` (:578-579) — Qwen4's `Qwen4MoeForConditionalGeneration` should match that path; the fallback `model.model.layers` covers the rest.
- Capture hooks note MoE projections flatten the token grid and fire sparsely per module (:974-975, :996-1000) — structure already MoE-aware.

**Not established without a run:** whether `unwrap_peft_target` (:138) covers every wrapped Qwen4 projection, whether the KL and raw-text-LL scorers behave identically on a MoE (they are architecture-agnostic — full-logit KL vs baseline, token log-probs), and the actual module count discovery produces on the real model. The tiny-vehicle discipline from Inkling applies; *unverified: whether a tiny Qwen4 config loads under `qwen4_moe` in our pinned transformers 5.24.1 — the repo pins `transformers_version: 5.26.0.dev0`, which may exceed what the engine supports.* That version gap is the single biggest engine-side unknown; it goes to Himagsik's gap map.

## 3. Vision tower — verdict: out of scope, leave untouched (inferred, recommendation)

The vision tower is a separate 27-layer ViT (hidden 1152) feeding the language model through out-projected tokens. Abliteration targets text-model refusal behaviour; the vision path carries no refusal logic. Leave every vision weight untouched: it keeps image behaviour bit-identical, shrinks nothing, and the engine's multimodal layer path already isolates `language_model.layers`. Record in the run receipt that vision weights were untouched. Only revisit if a text-only ablated export later breaks vision-tower-dependent serving (e.g. an engine requiring the vision branch consistent with the text config).

## 4. MTP head — verdict: leave untouched (inferred, recommendation)

The MTP layer (1 hybrid full-attention layer, ~2 B params) is a speculative-decoding auxiliary head. It sits after/aside the main stack; abliteration edits to the 40 main blocks do not require touching it. Keep it in the export: engines that ignore it are unaffected, engines that support Qwen4 MTP (TokenSpeed et al.) keep the speedup. Ablating it adds KL surface for no refusal benefit. Document "MTP untouched" in the model card.

## 5. Licence and attribution obligations (established + inferred)

- **Model weights: Apache-2.0** (LICENSE in-tree at the pinned revision; README `license: apache-2.0`). Obligations for a derived artifact: retain the Apache-2.0 licence text/notice, state that changes were made (the model card's standard "This is a derivative of…" line satisfies this), and keep upstream attribution.
- **Attribution:** the repo ships BibTeX (`@techreport{qwen2026design…}`, `@misc{qwen4-35ba3b…}`) — carry both entries into the derived model card, plus a "Base model: Qwen/Qwen4-35B-A3B @ c06f0c19" pointer at the exact revision.
- **No conflict with our AGPL side:** the heretic/filibustero *engine* stays AGPL-3.0-or-later; the *weights* are Apache-2.0. AGPL covers the code that produced the artifact, not the artifact — no copyleft contamination of the weights, and no licence work beyond the Apache notice set.
- No Hub publishing happens without dani; the checklist (Limbag) owns the concrete card fields.

## 6. Capability-eval suitability (inferred)

Keep PIQA + GSM8K for continuity with the Inkling cycle (banked base refs, same harness, same batch discipline) and the 283-prompt abliteration-eval set for refusal/over-refusal. Mechanically both work on a MoE — they need only a causal-LM forward. Three adjustments the MoE + thinking-mode reality forces:

1. **Thinking mode pollutes refusal scoring.** Default `reasoning_effort: high` emits reasoning content before the answer; `REFUSAL_MARKERS` matching (src/heretic/scorers/keyword_rate.py:11) applied to raw generation will mis-read reasoning prose as refusals (the Inkling scorer-looseness lesson exactly). Pin one policy pre-registered: either `reasoning_effort: off` (config's documented equivalent of `enable_thinking=False`) for all scored legs, or strip reasoning content before marker matching. Do not mix across legs.
2. **Tokenizer discipline is stricter than Inkling's.** The reference implementation (tiktoken, `trust_remote_code=True`) and the Jinja compat template *produce different token IDs* (README's own warning). Pin the reference implementation for every scored leg, base and export alike — a mid-cycle template switch invalidates deltas.
3. **Throughput:** 3 B active/token is cheap; the full BF16 weights (113.7 GB) are not. PIQA/GSM8K on dagul ran a 26.4 B model in ~2 h for 1319 GSM8K items; Qwen4's forward cost per token is comparable (3 B active), so runtime should be similar, but memory residency (§7) is the constraint, not compute.

**Memory feasibility (derived):** 113.7 GB weights + activations + adapter optimizer state on dagul's 123 GB UMA is tight — the Inkling 26.4 B run reserved 57 GiB for the model alone. Expect CPU-offload of expert banks or a quantized-frozen-base + BF16-adapter scheme (Giling's EXL3 feasibility verdict is the natural place to quantify this; frozen experts in EXL3 are NOT straightforwardly trainable — flag, do not assume).

## 7. Open questions this desk could not settle (honesty list)

- `qwen4_detector.py` — file never read; purpose unverified (name suggests a detector module; do not assume).
- Whether `transformers 5.24.1` (our pinned venv) loads `qwen4_moe` at all vs the repo's `5.26.0.dev0` — untested; decides whether the engine feature branch starts with a version bump.
- Actual discovered-module count on the real model (§2.1 arithmetic is from config, not from a run).
- Whether a tiny Qwen4 vehicle exists or must be constructed for the shim/validation pass.
- Exact expert tensor names in the safetensors index (`model.safetensors.index.json`, 150 KB, not parsed this pass — Himagsik/Giling should read it before any export work).
- Benchmark table on the card is an image, not text — no verified baseline numbers for capability bars from the card itself; base-leg PIQA/GSM8K must be measured on dagul before bars lock (stage 2).

## 8. Transferable take-4 lessons (established, from our record)

1. **Pre-registered bars lock before any scored run** — the stage-2 lock discipline stands; propose numbers from the Inkling set (refusal ≤8/100 hard-fail form, KL ≤0.15, PIQA within ±2 pts of measured base, GSM8K within ±6 pts, over-refusal ≤6/83 AND ≤ base+5 pts, harmful ≤10/200 AND ≤ base) and let Himagsik's gap map adjust for MoE measured base rates.
2. **Score the export, never the in-memory trial** (exported-pass discipline; the W44 export-index lesson) — for Qwen4 this means the ARA merge must serialize the full BF16 model (113.7 GB, ~33 shards) and every scored read goes through the merged tree, with hashes.
3. **Sanitised configs on export** — the take-4 audit fixes (`quantization_config: None`, explicit `model_max_length`) apply verbatim.
4. **Raw-text objective first.** The take-4 audit showed the optimizer had no signal for the PIQA toll; the raw-text LL objective (now `src/heretic/scorers/raw_text_ll.py`) is architecture-agnostic and is the right lead objective for a MoE where per-module attribution is murkier.
5. **Scorer looseness pre-check** — before any refusal count, run the marker-match audit against prompt text (the harmful-12/200 lesson: prompt-echo matches inflate counts).
6. **Halved capture sets on dagul** (65.8 GB OOM lesson) — and on Qwen4, §2.1(b)'s sparse-block restriction before anything else.
7. **Chain-runner argv hygiene** (the `sys.argv`-trim fix) and the two-identical-failures stop rule — carry over unchanged.
8. **`--model` always explicit** (main.py:371 heuristic eats argv) and `trial_index` in config, not CLI — both standing engine gotchas.

## 9. Handoffs

- **Himagsik (gap map):** §2.1 capture-memory options (recommend (b)), transformers version gap (§2.2/§7), thinking-mode scorer policy (§6.1), tiny-vehicle question, module-I/O batched path as the MoE-native route.
- **Giling (EXL3 feasibility):** §6 memory arithmetic, frozen-EXL3-base trainability question, `tokenizer-compat/` vs reference-tokenizer for EXL3 conversion (tiktoken.model roundtrip), 33-shard index reading.
- **Limbag (artifact checklist):** §5 licence/attribution set, §3/§4 "vision + MTP untouched" card statements, `qwen4_detector.py`/`processing_qwen4.py` self-containment question, naming under `dakeldani/`.
- **fili-cyber:** weight pointer + hashes only after the run; nothing to hand yet.
