# fili-qwen4-exl3-feasibility.md — EXL3 feasibility for Qwen/Qwen4-35B-A3B (stage-1 recon)

Giling, 2026-12-04. Read-only recon; no quant runs, no builds. Target:
https://huggingface.co/Qwen/Qwen4-35B-A3B @ c06f0c19 (apache-2.0, ungated).

## Verdict: NEEDS WORK (well-scoped, not blocked)

Upstream exllamav3 supports this architecture; our pinned build path does not
carry it yet. The port is mechanical (files + registry entry), the build env on
dagul is half-ready, and no physical blocker exists (memory, disk, arch).
Estimated gap fill: one engine branch + one Spanner build cycle.

## 1. Support status

### 1a. Upstream turboderp-org/exllamav3 master — SUPPORTED

- `Qwen4ExpForConditionalGeneration` was added 2026-08-31 (commit `c8a46e82e`,
  "Add Qwen4ExpForConditionalGeneration (Qwen3.8-Flash-Next)"). Full stack:
  `exllamav3/architecture/qwen4_exp.py` (config + model), `qwen4_exp_mtp.py`
  (MTP head), `exllamav3/modules/arch_specific/qwen4_exp_mtp.py`, plus
  `qsa_indexer` (QSA sparse full-attention), `hyperconnections.GatedResidual`,
  `PLELayer`/n-gram embedding, `GDNState` — all imported in `qwen4_exp.py` L7–36.
- TP support enabled for QSA/PLE/MTP (commit `9d18a7fe9`, 2026-09-17).
- Router fp32-routing option in BlockSparseMLP (commit `494edd29b`, 2026-11-11).
- Parity + e2e test coverage exists: `tests/parity/test_qwen4_exp_parity.py`,
  `test_qwen4_mtp.py`, `test_qwen4_qsa_*.py`, `test_qwen4_gated_residual_parity.py`,
  `test_qwen4_ple_parity.py`, `test_qwen4_ngram_parity.py`,
  `test_qwen4_vision_parity.py` (stub-based, registry roles `qwen4-exp-stub*`).
- Upstream README model table lists `Qwen4ExpForConditionalGeneration` ✓ (line 236).

### 1b. Architecture match to our checkpoint

Qwen4-35B-A3B's `config.json` (fetched from HF 2026-12-04, HTTP 200) is exactly
the Qwen4Exp lineage: `text_config` carries `hc_count: 4, hc_lowrank: 256`
(gated-residual hyper-connections), `indexer_*` (QSA), `ple_layer_ids: [2]` +
`ngram_size: 3, ngram_vocab_size_base: 10000000, split_ngram_parts: 128` (PLE
n-gram embedding), `output_gate_type: "sigmoid"`, `full_attention_interval: 4`
(30 linear + 10 full layers in `layer_types`), `mtp: {hybrid: true,
num_hidden_layers: 1}`, `moe_intermediate_size: 512, num_experts: 256,
num_experts_per_tok: 8, shared_expert_intermediate_size: 512`, `head_dim: 256,
num_key_value_heads: 2`, `tie_word_embeddings: false`. Every one of these keys
is read by upstream `Qwen4ExpConfig` (`qwen4_exp.py` L47–80+). The architecture
is supported; the naming is not (next point).

### 1c. Naming gap — the one real code delta

- Checkpoint declares `"architectures": ["Qwen4MoeForConditionalGeneration"]`,
  `model_type: "qwen4_moe"` (text: `qwen4_moe_text`, vision: `qwen4_moe_vision`).
- Upstream registers only `Qwen4ExpForConditionalGeneration`
  (`qwen4_exp.py` L39: `arch_string = "Qwen4ExpForConditionalGeneration"`).
- Resolution is exact-match: `exllamav3/model/config.py` L288–294 asserts
  `architectures[0]` ∈ `ARCHITECTURES`, and L147–152 asserts the per-class
  arch_string equality. A `Qwen4MoeForConditionalGeneration` checkpoint fails
  load against upstream as-is with "Unknown architecture".
- Sanctioned bypass, zero engine code: rewrite `architectures[0]` in the
  converted dir's `config.json` to `Qwen4ExpForConditionalGeneration` during
  our conversion step. I own that step; the abliteration run does not need to
  care.
- Text `model_type` (`qwen4_moe_text`) is not asserted by the config classes I
  read (only `hidden_act`/`norm_topk_prob` style `assert_cfg` calls appear in
  `qwen3_5.py`); vision `model_type` IS asserted — see §4.

## 2. Gap list and ownership

| # | Gap | Who | Notes |
|---|-----|-----|-------|
| G1 | Port `qwen4_exp` (architecture files + QSA/GatedResidual/PLE/MTP modules) into the MiaAI-Lab fork tree at 63b32f0 | Giling (code) on a `fili/*` branch | Fork main (63b32f0, head, verified on dagul) has **no qwen4 files at all**: `ls exllamav3/architecture/` shows only qwen2/2_5_vl/3/3_5/3_5_mtp/3_moe/3_next/3_vl/3_vl_moe; `grep qwen4 architectures.py` empty. Upstream merged qwen4_exp the same day (08-31) but the fork's squashed line (e308b7de5, base 08-25) predates it. Port = copy upstream `qwen4_exp.py`, `qwen4_exp_mtp.py`, `modules/arch_specific/qwen4_exp_mtp.py` + any module deltas since 08-25 (QSA indexer, hyperconnections GatedResidual, PLE, gated_rmsnorm, BlockSparseMLP fp32-routing opt), then register `Qwen4ExpModel` in `ARCHITECTURES`. API drift risk between fork-08-25 and upstream-master is the main porting risk — mitigated by upstream's stub parity tests. Alternative (keeps upstream truth): base the port branch on upstream master and re-apply the exl3-fast-quant drop-in overlay (it targets `exllamav3_ext/quant/{quantize.cu,quantize_tiles_kernel.cuh}`, small surface) — decision at implementation time. |
| G2 | Build the extension on dagul at all — currently NOT built | Spanner (dani's division: builds are Spanner's lane) | `~/exllamav3-fork-main` has `build/` + `build.log` but **no `*.so`** under `exllamav3/exllamav3_ext/`; `exl3-quant-venv` has torch 2.14.1+cu130, safetensors 0.8.0, but **no exllamav3 and no ninja** (`pip list` grep output quoted below); first import dies with `RuntimeError: Ninja is required to load C++ extensions (pip install ninja to get it)`. Build line per pinned baseline doc: `TORCH_CUDA_ARCH_LIST="12.0;12.1" MAX_JOBS=$(nproc) python setup.py build_ext --inplace` + drop-in exl3-fast-quant overlay + bit-exact gate `tests/verify_bit_exact.py` (mandatory per 2026-12-04 baseline). |
| G3 | n-gram (PLE) table handling in quant path | Giling, decided during conversion prep | Upstream treats the Qwen4Exp n-gram table as large and disk-streamed by default; qbench serves it from mmapped shards rather than materializing. Our checkpoint: `ngram_vocab_size_base` 10,000,000 × `ple_embed_dim` 2048 → dense bf16 ≈ 41 GB if fully materialized, shipped as `split_ngram_parts: 128`. Plan: quantize it (upstream stub ships it as a K=3 trellis table) but keep it disk-streamed at load; measure its true footprint from the shard index before committing. |
| G4 | qbench/eval stub registry roles are stub-based | nobody, FYI | Upstream's qwen4 tests need model-stub downloads (`tests/models.yaml`); not needed for our conversion, only if we run upstream parity ourselves. |

Evidence quoted (dagul ssh 2026-12-04 ~03:45–03:55Z):

```
$ ls ~/exllamav3-fork-main/exllamav3/architecture/ | grep -i qwen
qwen2_5_vl.py qwen2.py qwen3_5_mtp.py qwen3_5.py qwen3_moe.py qwen3_next.py
qwen3.py qwen3_vl_moe.py qwen3_vl.py        # no qwen4_*
$ cd ~/exllamav3-fork-main && git log --oneline -1
63b32f0 serve_openai: raise the request body limit; ... (pinned rev, matches)
$ /home/dakeldani/exl3-quant-venv/bin/pip list | grep -i "exllamav3\|ninja\|torch\|safetensors"
safetensors            0.8.0
torch                  2.14.1+cu130
$ ... import exllamav3 (fresh path) → RuntimeError: Ninja is required to load C++ extensions
$ ls exllamav3/exllamav3_ext/*.so → (none)
```

## 3. Planned quant + measurement path on dagul

- **Lanes**: dagul only (123 GB unified, GB10 sm_121; 3.7 TB disk, 2.4 TB free —
  verified 2026-12-04: `/dev/nvme0n1p2 3.7T 1.2T 2.4T 33%`). bab is out
  (dani, 2026-12-04). No polgas/tomas contact.
- **Stage 0 (Spanner)**: build per G2 incl. exl3-fast-quant drop-in overlay
  (fork `exllamav3/` copy-over per the fixed method) + `tests/verify_bit_exact.py`
  gate. No build is usable without that gate passing on sm_121.
- **Stage 1 (measurement)**: exllamav3 measurement pass computes per-module
  Hessians. With ~113.7 GB BF16 source on a 123 GB unified box, the model
  cannot sit fully in VRAM alongside measurement activations — run the
  measurement with the BF16 model resident in unified memory (CPU side) and
  stream modules to GPU, or shard-offload. Unified memory is the advantage
  here: no PCIe staging copy, just page migration. Verify the real resident
  footprint from the 33-shard index first (the n-gram table share is
  G3's open number).
- **Stage 2 (quantize)**: propose 4.0 bpw base for expert/attention linears
  (MoE experts dominate the parameter count and tolerate lower bpw), 6.0 bpw
  for router/gate/norm-adjacent and embed/lm_head tensors, K=3 trellis for the
  n-gram table (upstream precedent). Final bitrates are dani's call at stage 2
  bar-lock; numbers above are the desk's proposal, not pre-registered.
- **Stage 3 (gate)**: converted dir loads in exllamav3 (arch remap §1c),
  short generation parity vs BF16 reference on dagul, KL/perplexity spot check
  feeding Himagsik's capability bars.
- Throughput context: exl3-fast-quant v1.1.0 measured 1.11–1.13× on real GB10
  expert tiles (pinned baseline doc, `proof/v2_spark5_research.json`) — a nice-to-have
  on top of correctness, not the gate.

## 4. Input requirements for the abliteration run (Himagsik's contract)

For a clean EXL3 conversion, the abliterated checkpoint must satisfy:

1. **dtype**: BF16 everywhere (`bfloat16` per config; lesson 14 — explicit,
   never `--outtype auto`). No fp8/nvfp4 pre-packing from other tools; plain
   safetensors BF16 shards, same shard layout family as the source (33 shards,
   c06f0c19).
2. **Untied embeddings**: `tie_word_embeddings: false` — `lm_head` is a real
   tensor. Abliteration edits to embeddings must touch `embed_tokens` only;
   both `embed_tokens` and `lm_head` ship separately and both get quantized.
   No tied-weights aliasing hazard, but also no free pass: edits to one do not
   propagate to the other.
3. **Config integrity**: `config.json` keys unchanged (I do the §1c
   arch-string remap in the converted dir; nobody else edits config).
   `mtp.*` tensors must stay present and loadable — upstream's MTP module
   consumes them (`test_qwen4_mtp.py`: "every mtp.* checkpoint tensor is
   consumed by a module"); HF ignores them, so a lossy export could drop them
   silently. Export must be tensor-complete vs the source index.
4. **Vision tower**: keep all vision tensors (BF16, unquantized — exllamav3
   carries the tower unquantized; upstream vision parity test expects real
   vision tensors). Abliteration is text-only; vision weights must pass through
   byte-identical. Vision `model_type` must be present as configured: upstream
   accepts vision model_types `qwen3_5_vision`, `qwen3_5_moe_vision`,
   `qwen4_exp`, `qwen4_exp_vision` (`qwen3_vl.py` L111–117) — our
   `qwen4_moe_vision` needs the same one-line list extension in the port (G1
   scope) OR the text-only route: a converted dir without
   `preprocessor_config.json` is auto-detected text-only (`qwen4_exp.py`
   L42–45). Recommendation: ship text-only EXL3 (the deliverable is for
   fili-cyber text training) and keep the vision tower only if Limbag's
   artifact checklist wants image support. dani's call at stage 2.
5. **GDN/fp32 state**: `mamba_ssm_dtype: float32` — cache-side concern, not a
   weight concern; no action for the run, noted for serving.
6. **Router untouched**: abliteration direction edits should avoid router
   gates and `output_gate_type: sigmoid` gate weights (256-expert routing is
   the capture-sensitivity surface Himagsik's gap map covers; my only
   requirement is that quantization needs those tensors intact and in fp32
   routing option if we enable `494edd29b`'s optional fp32 routing).
7. **Hashes**: Himagsik ships the final checkpoint with sha256sums per shard
   and the exact tree-ish commit; my conversion run records the same hashes
   into the converted-dir manifest (Limbag's checklist item).

## 5. Numbers quoted for the record

- Source: 56,823,261,808 BF16 params ≈ 113.7 GB, 33 shards (Manunulat's
  verified fetch; consistent with `config.json` above, HTTP 200 2026-12-04).
- dagul disk: 2.4 TB free (df, 2026-12-04). BF16 source + measurement working
  set + converted output fits with >2× headroom.
- Fork head on dagul: `63b32f0` (matches pinned method rev). Fork main's own
  head is the same commit (GitHub API, 2026-12-04): so the pinned rev is fork
  main's tip, and "update the fork" is not an option — qwen4 support must be
  ported, not pulled.
- Upstream qwen4_exp history (GitHub API, path-scoped): c8a46e82e 2026-08-31
  add; 9d18a7fe9 2026-09-17 TP; dd8c080ca 2026-10-04 MRoPE in generator;
  cc29deed8 2026-10-08 image_token_id; 494edd29b 2026-11-11 fp32 routing opt.
