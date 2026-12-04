# fili-qwen4-artifact-checklist.md — Qwen4-35B-A3B release-artifact requirements (checklist only)

Stage 1 deliverable. Owner: Limbag (pub). Check date for every Hub/runtime claim below: **2026-12-04**.
No publishing, no uploads — checklist and naming proposal only. dani presses any upload.

Base: `Qwen/Qwen4-35B-A3B` @ sha `c06f0c19`, apache-2.0, ungated, `model_type: qwen4_moe`,
`Qwen4MoeForConditionalGeneration` (multimodal: vision tower + text). ~56.8B BF16 params
(~113.7 GB, 33 safetensors shards).

---

## 1. Full EXL3 repo file set

A self-contained EXL3 artifact must carry, minimum:

| file | source | notes |
|------|--------|-------|
| `*.exl3` (quantized weights) | exllamav3 from abliterated BF16 | one file per shard-slice, or single packed file per dani's call |
| measurement / quant metadata | exllamav3 output (e.g. `*.metadata.json` / quant stats) | bitrates, measurement set id, quant config |
| `config.json` | base, trimmed to what the EXL3 loader expects (text config + `model_type: qwen4_moe` + `architectures`) | keep `transformers_version` pin honest |
| `generation_config.json` | base, carried over | do not regenerate blindly |
| `tokenizer.json` + `tokenizer_config.json` (+ `special_tokens_map.json`) | base | required for self-contained loading |
| `chat_template.jinja` / chat template in tokenizer_config | base | must ship, always |
| `processor/preprocessor_config.json` + `processor_config.json` | base | multimodal model — do NOT drop the vision companion configs |
| custom files: `tokenization_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py` | base | decide: carry in full at lowest priority (self-contained loadability) — a loader that imports them is required if processing_qwen4.py references them |
| `LICENSE` (apache-2.0 full text) | Apache 2.0 text | mandatory |
| `README.md` / model card | out | see §3 |
| `MODEL_CARD` / quant provenance note | ours | see §3 |
| `.gitattributes` (LFS) | per repo convention | LFS for `*.exl3` |

Vision tower: decide whether the artifact is text-only abliterated (vision untouched, carried) or full.
Recommendation: carry vision tower config but mark text path in the card — do not claim full-model EXL3
support until Giling's feasibility verdict lands.

## 2. Metadata requirements

- base-model pointer: repo `Qwen/Qwen4-35B-A3B`, sha `c06f0c19`, full URL.
- licence: `apache-2.0` — full text + attribution to Qwen (base author), with our abliteration stated as the change.
- quant settings: bitrates, measurement set, EXL3 quant config (EXL3 bitrate family) — in README, not config.
- engine provenance: abliteration engine branch (fili/*), heretic version, exact command line.
- hashes: sha256 of the quantized weights file(s), recorded with check date.

## 3. Model-card mandatory fields

- base model id + revision + sha
- licence verdict (apache-2.0, green, checked 2026-12-04)
- what we changed (abliteration, method one-liner)
- **pre-registered bar numbers** (locked at stage 2; do NOT fill blank — insert before publish):
  refusal before/after, capability retention, KL/delta vs BF16 reference
- honest caveats:
  - text-only abliteration vs vision tower status
  - MoE: per-expert fidelity not separately verified; capability retention is n/a-measured, not asserted
  - EXL3 numerics vs BF16: KL/delta must be reported, not rounded
- no unverified performance claims

## 4. Proposed artifact naming (proposal, not decided)

`dakeldani/Qwen4-35B-A3B-heretic` (following Inkling pattern `dakeldani/<Base>-heretic`).
Alternative: `dakeldani/Qwen4-35B-A3B-exl3-heretic` if the EXL3 format marker should be explicit.
No HF org; namespace `dakeldani/…` per standing decision (2026-11-28).

## 5. fili-cyber handoff inputs

- weight pointer: `dakeldani/Qwen4-35B-A3B-heretic` + sha + file list
- hashes (sha256) of the `.exl3` weights
- notes: EXL3 layout, quant settings, measured KL/delta, base sha, abliteration engine branch
- text-only scope statement (vision tower carried but unabliterated, unless decided otherwise)
- do not ship BF16; EXL3 only

## 6. Gates before any prep (checklist)

- [ ] licence row green for Qwen (apache-2.0) — verified 2026-12-04 in dossier
- [ ] Giling EXL3 feasibility verdict exists
- [ ] Himagsik bars locked at stage 2
- [ ] engine branch with qwen4_moe support exists
- [ ] checklist doc reviewed by dani
