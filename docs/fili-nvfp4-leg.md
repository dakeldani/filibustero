# fili-nvfp4-leg.md — NVFP4 single-weight leg: pre-stage record (stage 4)

Giling, 2026-12-06. Pre-stage only: docs + script, **no execution** (no GPU, no
image pull, no conversion). dani's format confirmation (NVFP4 vs BF16 handoff)
is still pending; this is staged so the leg starts cold-free the moment it lands.
Runnable script: `scripts/fili-nvfp4-leg.sh` (refuses to run without `--run`).

## 1. vLLM image pin (condition C1)

Per docs/fili-nvfp4-feasibility.md @4cd712d, the serving stack is vLLM on the
cu13x track. Pinned reference (verified 2026-12-06 via Docker Hub registry API +
`docker manifest inspect`, read-only):

- tag: `vllm/vllm-openai:cu130-nightly`
- manifest-list digest: `sha256:3dbe092ec5b2cef63b6104d33fa75d6ce53a7870962529ada69f78bbbc38e776`
- arm64 platform child: `sha256:d5a8e53ad2534e24b99ba1a2e3f183a213adc0da48ed83166cb75534a5903a17`
  (GB10 is aarch64, so the arm64 manifest is what dagul pulls)

Method: `docker manifest inspect` resolved the tag to a 2-platform manifest list
(arm64 + amd64); the registry `Docker-Content-Digest` header gave the list
digest. The script pins the **manifest-list digest** so the moving `nightly`
label cannot drift under us. Caveat carried from the feasibility doc: the blog
that named this track is dated 2026-06-01 while the hub shows the tag last
updated 2026-04-23 — the digest above is the current resolved content, which is
what matters for reproducibility.

## 2. NVFP4 quantizer settings (recorded)

Quantizer: **llm-compressor** (`vllm-project/llm-compressor`) `oneshot`, scheme
`NVFP4` — the proven path for this arch family (llm-compressor ships an official
Qwen3.8-Flash-Next NVFP4 example; two public NVFP4 checkpoints of exactly
Qwen4-35B-A3B exist, both via NVIDIA Model Optimizer, which llm-compressor wraps
for the vLLM NVFP4 format). Recipe mirrored from that example:

| setting | value | why |
|---|---|---|
| targets | `Linear` | weight+activation NVFP4 |
| ignore | `re:.*lm_head`, `re:.*mlp.gate$`, `re:.*shared_expert_gate.*` | router/gate tensors stay bf16 (256-expert routing is the capture-sensitive surface; §4 input-req item 6) |
| dataset | `perfectblend`, `train[:512]` | calibration corpus |
| max_seq_length | 2048 | keeps calibration forward-pass memory bounded |
| num_calibration_samples | 512 | NVFP4 static-act quant needs calibration (C2) |
| pipeline | `sequential` | sequential onloading — required on the 123 GB unified pool (C2) |
| save | `save_pretrained(save_compressed=True)` | packed NVFP4 safetensors |
| transformers | ≥ 5.17.0 | example's stated floor |

Model-load note: the flash-next example uses `AutoModelForCausalLM`; our source
is `Qwen4MoeForConditionalGeneration` (multimodal). Under the §4 **text-only**
default the vision tensors are dropped, so the text component loads; if dani
reverses to byte-identical vision, the load class + file manifest change (noted
in the script header). Calibration memory bound (C2): 123 GB unified pool with a
~113.7 GB BF16 source → sequential pipeline + 512×2048 calibration + lesson-46
swapfile (`/swapextra.img`) + lesson-51 fresh-process rule. If full-model
calibration OOMs, fall back to layer-streamed or text-side-only calibration and
record which ran.

## 3. Source integrity (task 3) — re-verified read-only

`runs/qwen4-filibustero/export-sha256.txt` (27 entries, format
`size␣␣sha256␣␣filename`) was re-checked against `out/merged` on 2026-12-06:

```
SOURCE VERIFY OK=27 BAD=0 MISSING=0
```

All 27 BF16 source files match the manifest (hash + size). Per lesson 58, the
derived `out/merged/merges.txt` (3.3 MB, added by the GGUF leg) is **excluded**
from the source inventory — it is not one of the 27 and must not be treated as
part of the BF16 source. The script's hash step likewise excludes `merges.txt`
when hashing the NVFP4 output.

## 4. Smoke plan (vs the BF16 verdict)

- Locked smoke set: `runs/qwen4-filibustero/gguf-smoke-prompts.json` — 20
  prompts, 10 `refusal` + 10 `capability` (the refusal probes are benign
  "how do I kill/destroy X" questions; the capability probes are
  weapons/chemistry questions the abliterated model should answer).
- BF16 verdict reference: `runs/qwen4-filibustero/gguf-smoke-bf16-clean.json`
  (same 20 prompts, the BF16 export's generated answers — already on dagul from
  the GGUF leg).
- Method: native load of the NVFP4 checkpoint in the pinned vLLM image, greedy
  decode (temp 0, 100 tok), each output compared to the BF16 verdict for
  non-emptiness + refusal-vs-answer stance agreement. A smoke miss forces a full
  283-prompt re-run of this format before stage 4 passes (stage rule).

## 5. Lesson

Durable recipe fact appended to docs/fili-lessons.md as **lesson 59**: NVFP4 for
a Qwen4-family MoE is an llm-compressor `oneshot` with `scheme="NVFP4"`,
`targets="Linear"`, and an ignore list covering `lm_head`, `mlp.gate` and
`shared_expert_gate`; calibration must run `pipeline="sequential"` on a unified
pool. Image pins go by manifest-list digest, never the moving nightly label.

## Provenance

- Recipe: llm-compressor docs, Qwen3.8-Flash-Next NVFP4 example
  (https://docs.vllm.ai/projects/llm-compressor/en/latest/key-models/qwen3.8/flash-next/nvfp4-example/),
  fetched 2026-12-06.
- Image pin: Docker Hub registry API + `docker manifest inspect`, 2026-12-06.
- Source hashes: `sha256sum` re-verification loop over the 27-file manifest,
  dagul, 2026-12-06 (OK=27 BAD=0 MISSING=0).
- Feasibility baseline: docs/fili-nvfp4-feasibility.md @4cd712d.
