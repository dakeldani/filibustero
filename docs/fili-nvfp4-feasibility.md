# fili-nvfp4-feasibility.md — NVFP4 path on dagul (GB10 / sm_121), stage-4 pre-check

Giling, 2026-12-06. Read-only pre-check, recorded before any conversion work,
per the stage-4 order. No conversions, installs or builds were run for this doc.

## Verdict: NATIVE fp4 — GO, with two pinned conditions

dagul's GB10 (sm_121) has native FP4 tensor-core paths, and the target serving
stack (vLLM, official cu13x image track) serves NVFP4 checkpoints natively on
sm_121 with FP4 kernels — not a dequant fallback. The exact target model
(Qwen/Qwen4-35B-A3B, qwen4_moe) already has public NVFP4 conversions produced
with NVIDIA Model Optimizer, which proves the quantizer and the serving path
know this architecture, vision tower included.

### Evidence

1. **Serving stack.** vLLM blog "vLLM on the DGX Spark" (2026-06-01,
   https://vllm.ai/blog/2026-06-01-vllm-dgx-spark): Spark is "consumer Blackwell
   silicon" sm_121 with "native FP4 paths" (also stated by the DGX Spark
   teardown, https://blog.kubesimplify.com/day-3-the-dgx-spark-unpacked-gb10-unified-memory-sm-121-and-the-one-reason-this-hardware-exists);
   the post serves a 120B NVFP4 MoE (Nemotron-3-Super-120B-A12B-NVFP4) on a
   single Spark via the official `vllm/vllm-openai:cu130-nightly`-class image,
   22.7–23.7 tok/s decode. It explicitly retires the older Spark FP4 gloom:
   "recent FlashInfer CUTLASS paths are much stronger than older Spark guidance
   suggests" — i.e. the 2025-12 PSA ("FP4 not properly utilized in current vLLM
   builds", NVIDIA forum) and the 2026-01 CUTLASS CuTe-DSL sm_121 tcgen05 gap
   (https://github.com/NVIDIA/cutlass/issues/2947) predate the current kernel
   paths. Backend note: quantized-linear/MoE backend stays `auto`; the FP4 path
   selection is release-specific, so the exact image is pinned before the smoke
   leg (condition C1).
2. **Quantizer knows the model.** Two independent public NVFP4 checkpoints of
   exactly Qwen/Qwen4-35B-A3B exist:
   - https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 — card tags: qwen4_moe,
     Model Optimizer (ModelOpt), NVFP4, Image-Text-to-Text (vision carried),
     apache-2.0. Produced "using NVIDIA Model Optimizer" (card).
   - https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4 — "produced
     with NVIDIA Model Optimizer".
   So the conversion tool is **NVIDIA Model Optimizer (nvidia/modelopt)**, and
   it handles qwen4_moe + vision. (llm-compressor also supports NVFP4 w4a4 —
   https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w4a4_fp4/ —
   but modelopt is the proven path for this exact arch; llm-compressor is the
   fallback if modelopt hits a version wall.)
3. **vLLM arch support.** vLLM CI lists "[Qwen4Exp] Support the NVFP4 KV cache
   for QSA on SM11x-12x" (buildkite.com/vllm run listing, fetched 2026-12-06) —
   the Qwen4 arch line has explicit SM11x–12x NVFP4 support, which covers sm_121.

### Conditions pinned before the NVFP4 leg

- **C1 — image pin.** Serve/validate on one exact vLLM image reference (release
  tag or digest from the cu13x track), never a moving nightly; the image goes in
  the conversion record. Kernel paths are release-specific.
- **C2 — calibration memory.** NVFP4 uses static activation quantization → a
  calibration pass over the BF16 source (~113.7 GB) is required. Reference
  runs of big-MoE NVFP4 oneshot used H100×80 GB + 500 GB host RAM
  (llm-compressor Kimi example); dagul has ONE 123 GB unified pool, so the
  calibration leg runs with minimal batch, a short calibration set, and no
  other resident model — with the lesson-51 rule in force (fresh process, no
  in-process reload after a long GPU leg). If the full-model calibration OOMs
  on the unified pool, fall back to layer-streamed calibration or reduce scope
  to text-side calibration; record whichever runs.
- **C3 — vision scope.** RadixArk proves the vision tower CAN ride the NVFP4
  export; whether OUR export carries it is dani's §4 contract decision (asked
  2026-12-06). The NVFP4 doc proceeds either way; only the file manifest
  changes.

## dagul state at pre-check (ssh 2026-12-06 ~17:55Z)

```
$ nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
NVIDIA GB10, 580.178.04
$ df -h / | tail -1
/dev/nvme0n1p2  3.7T  1.4T  2.2T  39% /          ← disk gate: 2.2 TB free, GO
$ ls runs/qwen4-filibustero/out/merged | wc -l
27                                            ← BF16 source present (17+1 shards + meta)
$ ls out/merged/processor_config.json processing_qwen4.py → present (multimodal export)
$ which vllm trtllm-build llama-cli  → none on host (serving runs in the vLLM container; C1 pin)
$ ls exllamav3-fork-main/exllamav3/exllamav3_ext/*.so → none yet (EXL3 build still pending, Spanner lane)
```

Note: `out/export-sha256.txt` was NOT found at the path the brief named
(`ls ../export-sha256.txt` exit 2). The stage-3 receipt records the 27-file
SHA-256 table; I will re-derive hashes from the receipt before converting, or
ask Himagsik for the file's real location.

## Plan (ordered, disk gate before each leg)

1. EXL3 leg: Spanner build gate first (extension + exl3-fast-quant overlay +
   `tests/verify_bit_exact.py` on sm_121), then measurement + quantize from
   `out/merged`, settings recorded, SHA-256 per output file.
2. NVFP4 leg: modelopt NVFP4 conversion from the same `out/merged` (C2
   calibration constraints), settings + SHA-256 recorded.
3. Smoke legs: EXL3 loads in exllamav3 on dagul CUDA; NVFP4 loads in the pinned
   vLLM image (C1); locked smoke set (10 refusal + 10 capability) vs the BF16
   verdict in the stage-3 receipt (docs/fili-qwen4-stage3-receipt.md @1383caf).
   Smoke miss → full 283-prompt re-run of that format (stage rule).

## Sources

- https://vllm.ai/blog/2026-06-01-vllm-dgx-spark (fetched 2026-12-06)
- https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 (fetched 2026-12-06)
- https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4 (search result)
- https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w4a4_fp4/
- https://docs.vllm.ai/projects/llm-compressor/en/stable/key-models/kimi-k26/nvfp4-example/ (memory figures)
- https://github.com/NVIDIA/cutlass/issues/2947 (superseded gap, context)
- https://blog.kubesimplify.com/day-3-the-dgx-spark-unpacked-gb10-unified-memory-sm-121-and-the-one-reason-this-hardware-exists
- buildkite.com/vllm CI listing (Qwen4Exp NVFP4 KV cache on SM11x-12x)
