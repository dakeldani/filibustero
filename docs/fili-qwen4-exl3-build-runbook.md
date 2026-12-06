# fili-qwen4-exl3-build-runbook.md — build-path pivot + Spanner runbook (stage 4)

Giling, 2026-12-06. Decision doc for the EXL3 build path; execution is
Spanner's lane (dani's division). No builds run for this doc.

## Decision: build from upstream master, re-merge the exl3-fast-quant deltas

The pinned method (fork main 63b32f0 + drop-in overlay) still stands for the
QUANTIZER, but the fork tree cannot serve the Qwen4 target: its 08-25 squashed
base predates the entire Qwen3.8/Qwen4Exp stack. Verified on dagul
(2026-12-06, ssh): the fork's tree has no qwen4 architecture files, no
`qsa_indexer.py`, no `PLELayer`, no `GatedResidual` (its
`modules/hyperconnections.py` exports only HyperConnection/ExpandStreams/
HyperHead), and the QSA cache layers the arch needs — a backport would drag in
arch files, modules, cache layers and the `hc_mix.cu` kernel across an API
drift of months.

Evidence (3-way quant-surface comparison, fetched 2026-12-06):

| file | exl3-fast-quant overlay | MiaAI-Lab fork main | upstream master |
|---|---|---|---|
| `quantize.cu` | 8,340 B | 7,860 B | 20,309 B |
| `quantize_tiles_kernel.cuh` | 21,029 B | 11,881 B | 14,784 B |

- Overlay ≈ fork line (drop-in valid ONLY against the fork tree, as pinned).
- Upstream master diverged: 323 diff lines in `quantize.cu`, 243 in
  `quantize_tiles_kernel.cuh` (fork-vs-upstream), plus a reworked quantize
  pipeline around them (coop autotune, optimized quantize paths).
- PIVOT: base = upstream `turboderp-org/exllamav3` master at a pinned SHA +
  re-merge the exl3-fast-quant deltas (kernel + argmin fix + sv rescaling +
  warm-started g_scale, ~570 diff lines over 2 files) onto upstream's current
  quantize files. The `tests/verify_bit_exact.py` gate arbitrates every step.
  Fallback if the merge stalls: plain upstream master build WITHOUT the
  speedup patch (lose 1.1–1.6× quant speedup + small quality adds; conversion
  correctness unaffected) — decision to record if taken.

## Spanner runbook (build leg, no-window)

```bash
# 0. box: dagul (192.168.50.34), GB10 sm_121, CUDA 13.0, venv torch 2.14.1+cu130
# 1. fresh checkout at a pinned SHA (record the SHA in the run record)
git clone https://github.com/turboderp-org/exllamav3 /home/dakeldani/exllamav3-upstream
cd /home/dakeldani/exllamav3-upstream && git checkout <PINNED_SHA>
# 2. venv prep (exl3-quant-venv lacks ninja — verified 2026-12-04 and 12-06)
/home/dakeldani/exl3-quant-venv/bin/pip install ninja
# 3. re-merge exl3-fast-quant deltas onto exllamav3/exllamav3_ext/quant/
#    {quantize.cu,quantize_tiles_kernel.cuh} (Giling provides merged files or
#    reviews Spanner's merge; the diff basis is in this doc's table)
# 4. build
TORCH_CUDA_ARCH_LIST="12.0;12.1" CUDA_HOME=/usr/local/cuda MAX_JOBS=$(nproc) \
  /home/dakeldani/exl3-quant-venv/bin/python setup.py build_ext --inplace
# 5. MANDATORY gate before anything else uses the build:
/home/dakeldani/exl3-quant-venv/bin/python tests/verify_bit_exact.py   # must PASS
# 6. report: exact commands, build tail, gate output, .so path, pinned SHA
```

## Blocker for scheduling

Spanner is not a member of group filibustero, so the build task cannot be
delegated from inside the group (delegate_work refused 2026-12-06: "Spanner is
not in filibustero, and work for this group stays in it"). dani/Manunulat:
add Spanner to the group, or relay this runbook to Spanner outside it.

## Conversion plan after the gate (unchanged from feasibility)

measurement (BF16 source `runs/qwen4-filibustero/out/merged`, 27 files,
unified-memory layer-streamed) → quantize (bitrates proposed in
docs/fili-qwen4-exl3-feasibility.md, final numbers at bar-lock) → native-load
smoke on dagul CUDA vs the BF16 verdict (stage-3 receipt @1383caf).
