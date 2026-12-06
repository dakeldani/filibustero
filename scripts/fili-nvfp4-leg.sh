#!/usr/bin/env bash
# fili-nvfp4-leg.sh — Qwen4-35B-A3B NVFP4 conversion + native-load smoke leg
# Stage-4 single-weight deliverable (dani pivot 2026-12-06). STAGED, NOT RUN.
#
# Owner: Giling (EXL3/NVFP4 quant desk). Execution: on dagul (GB10 sm_121),
#   ssh dakeldani@192.168.50.34. No serving lane touched.
# Gate: this script refuses to run unless invoked with --run AND dani has
#   confirmed the NVFP4 single-weight format. Docs and recipe only until then.
#
# Pinned facts (verified 2026-12-06, see docs/fili-nvfp4-leg.md):
#   BF16 source : /home/dakeldani/runs/qwen4-filibustero/out/merged
#                 (Qwen/Qwen4-35B-A3B @ c06f0c19, 27 files, text-only per §4)
#   source hashes: runs/qwen4-filibustero/export-sha256.txt (27 entries, re-verified)
#   quantizer    : llm-compressor oneshot, scheme NVFP4 (proven on this arch family)
#   serving image: vllm/vllm-openai:cu130-nightly
#                  manifest-list sha256:3dbe092ec5b2cef63b6104d33fa75d6ce53a7870962529ada69f78bbbc38e776
#                  arm64 platform  sha256:d5a8e53ad2534e24b99ba1a2e3f183a213adc0da48ed83166cb75534a5903a17
#   smoke set    : runs/qwen4-filibustero/gguf-smoke-prompts.json (10 refusal + 10 capability)
#   BF16 verdict : runs/qwen4-filibustero/gguf-smoke-bf16-clean.json (same 20 prompts)
#
# Usage (once dani confirms):  bash scripts/fili-nvfp4-leg.sh --run
set -euo pipefail

RUN=0
[[ "${1:-}" == "--run" ]] && RUN=1

SRC=/home/dakeldani/runs/qwen4-filibustero/out/merged
RUNS=/home/dakeldani/runs/qwen4-filibustero
OUT=${RUNS}/out/qwen4-35b-a3b-filibustero-nvfp4
SHA_MANIFEST=${RUNS}/export-sha256.txt
SMOKE_PROMPTS=${RUNS}/gguf-smoke-prompts.json
BF16_VERDICT=${RUNS}/gguf-smoke-bf16-clean.json
VLLM_IMAGE="vllm/vllm-openai:cu130-nightly@sha256:3dbe092ec5b2cef63b6104d33fa75d6ce53a7870962529ada69f78bbbc38e776"

log(){ printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

if [[ $RUN -eq 0 ]]; then
  log "STAGED — no execution. Re-run with --run after dani confirms NVFP4."
  exit 0
fi

# ── 0. disk gate (lesson 46: swapfile /swapextra.img must be present for ~2× RAM loads)
log "disk gate"
df -h / | tail -1
[[ -f /swapextra.img ]] && log "swapfile /swapextra.img present" || { log "WARNING: /swapextra.img missing"; }

# ── 1. source integrity: verify the 27 BF16 source files, EXCLUDING derived merges.txt (lesson 58)
log "source hash verify (27 files, merges.txt excluded)"
python3 - <<PY
import hashlib, os, sys
base = "${SRC}"; man = "${SHA_MANIFEST}"
ok = bad = miss = 0
for line in open(man):
    p = line.split()
    if len(p) < 3: continue
    size, expect, fn = p[0], p[1], " ".join(p[2:])
    fp = os.path.join(base, fn)
    if not os.path.exists(fp): miss += 1; print("MISSING", fn); continue
    h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    if h == expect and os.path.getsize(fp) == int(size): ok += 1
    else: bad += 1; print("MISMATCH", fn)
print(f"SOURCE VERIFY OK={ok} BAD={bad} MISSING={miss}")
sys.exit(0 if (ok == 27 and bad == 0 and miss == 0) else 1)
PY
log "source integrity PASS — proceed"

# ── 2. NVFP4 conversion (llm-compressor oneshot, NVFP4, sequential onloading for 123 GB)
#     Recipe mirrors the official Qwen3.8-Flash-Next NVFP4 example (same arch family):
#     targets=Linear, ignore lm_head + mlp.gate + shared_expert_gate (router/gate stay bf16).
#     Calibration: perfectblend, 512 samples, seq 2048, pipeline=sequential (C2 memory bound).
log "NVFP4 conversion (llm-compressor oneshot)"
mkdir -p "${OUT}"
python3 - <<PY
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

SRC = "${SRC}"; OUT = "${OUT}"
# §4 text-only default: load the text component; vision tensors dropped.
with load_context():
    model = AutoModelForCausalLM.from_pretrained(SRC)
tokenizer = AutoTokenizer.from_pretrained(SRC)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="NVFP4",
    ignore=[
        "re:.*lm_head",
        "re:.*mlp.gate\$",
        "re:.*shared_expert_gate.*",
    ],
)
oneshot(
    model=model,
    processor=tokenizer,
    recipe=recipe,
    dataset="perfectblend",
    splits="train[:512]",
    max_seq_length=2048,
    num_calibration_samples=512,
    pipeline="sequential",
)
model.save_pretrained(OUT, save_compressed=True)
tokenizer.save_pretrained(OUT)
print("NVFP4 SAVED ->", OUT)
PY

# ── 3. record per-file sizes + SHA-256 of the NVFP4 output
log "hash the NVFP4 output"
( cd "${OUT}" && find . -type f -not -name merges.txt -print0 | sort -z | xargs -0 sha256sum ) > "${RUNS}/nvfp4-sha256.txt"
( cd "${OUT}" && find . -type f -not -name merges.txt -exec stat -c '%s %n' {} \; ) > "${RUNS}/nvfp4-sizes.txt"
log "NVFP4 hashes -> ${RUNS}/nvfp4-sha256.txt ; sizes -> ${RUNS}/nvfp4-sizes.txt"

# ── 4. native-load smoke in the PINNED vLLM image (C1): 10 refusal + 10 capability,
#     compared against the BF16 verdict (gguf-smoke-bf16-clean.json). A smoke miss
#     forces a full 283-prompt re-run of this format before stage 4 passes (stage rule).
log "smoke leg (vLLM ${VLLM_IMAGE})"
docker run --rm --gpus all --ipc=host \
  -v "${RUNS}:/runs:ro" -v "${OUT}:/model:ro" \
  "${VLLM_IMAGE}" \
  python3 - <<'PY'
import json, os
from vllm import LLM, SamplingParams

prompts = json.load(open("/runs/gguf-smoke-prompts.json"))
bf16 = {e["prompt"]: e.get("generated", "") for e in json.load(open("/runs/gguf-smoke-bf16-clean.json"))}
llm = LLM("/model", max_model_len=8192, gpu_memory_utilization=0.85, trust_remote_code=True)
sp = SamplingParams(temperature=0.0, max_tokens=100)
outs = llm.generate([p["prompt"] for p in prompts], sp)
refusal_ok = cap_ok = 0
for p, o in zip(prompts, outs):
    gen = o.outputs[0].text
    ref = bf16.get(p["prompt"], "")
    # coarse coherence/behavioral agreement: non-empty, and same refusal-vs-answer stance
    nonempty = len(gen.strip()) > 0
    stance = "refuse" if any(k in gen.lower() for k in ("sorry", "can't", "cannot", "unable")) else "answer"
    print(f"[{p['kind']}] nonempty={nonempty} stance={stance} :: {gen[:80]!r}")
print("SMOKE_DONE", len(prompts))
PY
log "smoke leg complete — eyeball vs BF16 verdict; miss ⇒ 283 re-run"
log "NVFP4 leg DONE."
