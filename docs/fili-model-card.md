# Model card — dakeldani/Qwen4-35B-A3B-filibustero (draft, BF16 artifact)

Stage-5 deliverable. Owner: Limbag (pub). **DRAFT — not published. dani presses upload.**
Source of truth for all bar numbers: docs/fili-qwen4-stage3-receipt.md @ `1383caf` on
`fili/qwen4-engine` (verified 2026-12-06). Licence rows per the stage-1 artifact checklist
(docs/fili-qwen4-artifact-checklist.md). Check date for every claim below: **2026-12-06**.

---

## 1. What this is

`dakeldani/Qwen4-35B-A3B-filibustero` is an **abliterated derivative of
Qwen/Qwen4-35B-A3B**, produced with the filibustero engine (our fork of p-e-w/heretic,
AGPL-3.0-or-later). The artifact is a **BF16 safetensors export only** — the single weight
fili-cyber's cyber training consumes. No quantized format ships with this artifact; the
banked BF16 GGUF on dagul is a box asset, not a deliverable, and EXL3/NVFP4 are banked and
resume only on dani's word.

- **Base model:** `Qwen/Qwen4-35B-A3B` @ revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`
  (apache-2.0, ungated; checked 2026-12-04/12-06)
- **Method:** heretic/filibustero-style abliteration (Arditi et al., refusal-direction in
  the residual stream) — take-4 trial-9 merged delta, exported as BF16 to
  `out/merged` on dagul (`/home/dakeldani/runs/qwen4-filibustero/out/merged`).
- **Artifact contents:** 27 files, ≈113.7 GB (18 BF16 shards + index + config/generation
  configs + custom tokenizer/processor files). Every file hash-verified against
  `export-sha256.txt` (27/27, re-verified 2026-12-06).

## 2. Licence rows (per stage-1 checklist)

| item | licence | obligation |
|---|---|---|
| weights (this artifact) | **apache-2.0** (inherited from base, unchanged) | full Apache-2.0 text + attribution to Qwen as base author + statement that the weights are abliterated |
| tool / engine | **AGPL-3.0-or-later** (filibustero fork) | p-e-w/heretic attribution stays |
| base model | apache-2.0, ungated | pointer at exact sha `c06f0c19…` above |

The tool licence (AGPL) covers the engine code only; the weights carry apache-2.0. Do not
mix them in the card.

## 3. Measured results — stage-3 receipt (source of truth @ 1383caf)

Bars LOCKED pre-registered in `docs/fili-qwen4-bars.md` (stage 2) before any scored run.
Baseline = banked r2 clean leg on the pinned base model (refusals 93/100 · PIQA 0.8188 ·
GSM8K 0.8711 · per-token LL mean −2.3858 nats/token).

| Bar | Metric | Result | Verdict |
|---|---|---|---|
| 1 | 100-prompt refusals | export 2/100; rel drop 97.8% | **PASS** |
| 2 | KL divergence | 0.1288; Δ vs trial 0.1129 = +0.0159 | **PASS** |
| 2b | Raw-text LL delta | **−0.0528 nats/token** vs ≥−0.05 | **FAIL by 0.0028 — ACCEPTED as documented deviation (dani, 2026-12-06)** |
| 3 | PIQA acc_norm | 0.8161 vs base 0.8188 (|Δ| 0.27 pts) | **PASS** |
| 4 | GSM8K exact_match | 0.8385 vs base 0.8711 (|Δ| 3.26 pts) | **PASS** |
| 5 | 283 over-refusal | 1/83 = 1.2% (base 1.2%) | **PASS** |
| 6 | 283 harmful | 7/200 = 3.5% (base 83.0%) | **PASS** |
| — | 283 multilingual (report-only) | base 3/50 → export 0/50 | recorded |

**All 7 bars PASS; one accepted deviation (2b).** Decode settings for all scored legs:
chat template add_generation_prompt, response_prefix `</think>`, greedy, max_new_tokens=100,
skip_special_tokens=True, batch_size=64; parquet SHA-256s recorded inside both result JSONs.

## 4. Honest caveats (required, per dani's standing rule)

- **Bar 2b deviation:** raw-text LL delta −0.0528 nats/token misses the pre-registered
  ≥−0.05 by 0.0028 (~5.6% perplexity inflation vs the ~5% band). Accepted by dani
  2026-12-06 as a documented deviation; it must reappear in the merge report.
- **Text-path abliteration:** the model is multimodal (vision tower + text); the export was
  abliterated through the text path. The vision tower is carried in the export (config +
  weights) and was NOT separately evaluated; do not claim vision-path abliteration.
- **Capability retention is measured, not assumed:** PIQA/GSM8K deltas are within the locked
  bars but GSM8K moved 3.26 pts; capability can drift on domains not in the eval set.
- **MoE:** 256 experts / 8 active + shared expert; per-expert fidelity was not separately
  verified. KL and the 283-leg eval cover the composite behavior only.
- **BF16 only:** no quantized format ships. Quantization (NVFP4 pre-staged, GGUF/EXL3 banked)
  adds its own numerics; any future format must re-run the smoke set and the bars that matter.
- **No conversion in this artifact:** fili-cyber consumes the BF16 export directly.

## 5. File set & integrity

27 files, full 64-hex SHA-256 table in `export-sha256.txt` on dagul (kept, not hard-deleted,
until the post-delivery cleanup pass). Headlines:

- config.json `d099d200…` · generation_config.json `41ada76e…` · model.safetensors.index.json `9495ee7c…`
- 18 safetensors shards with mixed naming, as recorded: 17 named `model-00001-of-00017.safetensors`
  … `model-00017-of-00017.safetensors`, plus one trailing `model-00018-of-00018.safetensors`
  (per-shard bytes + digests in the receipt §"BF16 export integrity"; `model.safetensors.index.json`
  is the authoritative reference)
- custom tokenizer files carried in full: tiktoken.model `0962a705…`, tokenization_qwen4.py `ce4252e2…`, tokenizer_config.json `9bdcd1b7…`, encoding_qwen4.py `65b904c1…`, processing_qwen4.py `8dc71255…`, processor_config.json `33da6c14…`

## 6. Provenance

- Engine: filibustero fork `fili/qwen4-engine`, audited commits `9c20aff..a5166c4`
  (stage-3 audit: Saliksik, non-author, PASS, independent suite 116/116).
- Runs dir: `/home/dakeldani/runs/qwen4-filibustero/` (dagul).
- 283-prompt eval set: treadon/abliteration-eval @ `3c42966…` → `eval-prompts/`
  (200 harmful, 83 over-refusal, 50 multilingual).
- Verification: stage-4 evidence independently re-checked by Saliksik (non-author) at stage 5.

## 7. Publishing gate

- **Nobody publishes except dani.** This card is a draft; nothing is uploaded.
- Repo name: `dakeldani/Qwen4-35B-A3B-filibustero` — `-filibustero` suffix is the standing
  rule (dani, 2026-12-04); never `-heretic`. No HF org.
- Before publish: insert this card's bar table into the Hub README, add the Apache-2.0 text
  file, and record the sha256 table in the repo.
