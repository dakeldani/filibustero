# fili-gguf-recon.md — GGUF conversion leg: recon, toolchain state, and stop record

Stage-4 leg (Limbag, pub). **Cancelled by dani's 2026-12-06 pivot** (matrix stops; only the
single weight fili-cyber's cyber training needs is quantized, pending dani's confirmation —
NVFP4 recommended). This doc banks the recon/toolchain work so a revival costs nothing.

## 1. What was on the box when the leg started (2026-12-06)

- dagul (192.168.50.34): 20 CPU, 123 GB RAM, 3.7 TB disk (2.2 TB free at leg start), GB10 GPU.
- **No llama.cpp anywhere** (no clone, no binaries) — had to be built.
- venvs present: `exl3-quant-venv` (torch 2.14.1+cu130, transformers installed only after
  this leg), `.hf-cli` venv. No gguf python package, no tiktoken, no xgrammar, no pandas.
- Source verified first: all 27 files in `out/merged` hash-true against `export-sha256.txt`
  (OK=27 BAD=0) before any conversion work.

## 2. Toolchain brought up (all still on the box)

- Clone: `/home/dakeldani/llama.cpp` @ `8e821c7` (shallow, 371 MB).
- venv additions (exl3-quant-venv): gguf, transformers 5.26.0 (required by config),
  tiktoken, xgrammar (custom-tokenizer import dep), pandas+pyarrow (eval parquet reads).
- Build: `cmake -B build -DGGML_CUDA=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON`
  then full build → `build/bin/` has llama-cli, llama-quantize, llama-server, etc.
  Note: `llama-cli-impl`/`llama-server-impl` are separate targets; `llama-app` needs both.
- CPU-only build; GGUF leg did not need CUDA for the convert, and the smoke ran on CPU.

## 3. Architecture support — verified, with one dead end

- Upstream llama.cpp registers `Qwen4MoeForConditionalGeneration` → `conversion/qwen4exp.py`
  (converter class `Qwen4ExpTextModel`, runtime arch `qwen4exp` = `LLM_ARCH_QWEN4EXP`).
- Config shape matches: source config is `qwen4_moe` with 40-layer hybrid attention
  (3 linear + 1 indexed), 256 experts + shared, MTP layer, vision tower — all expected by
  the qwen4exp class (layer_types, indexer_*, ple_*, hc_*, mtp).
- **Dead end (fixed):** the tiktoken vocab path. The export ships a *custom* tokenizer
  (`tokenization_qwen4.py`, backend `custom`, `tiktoken.model`, no `tokenizer.json`, no
  `merges.txt`). `_set_vocab_qwen` in `conversion/base.py` expects `tokenizer.mergeable_ranks`
  on the tokenizer; the custom `Qwen4Tokenizer` exposes ranks only as
  `tokenizer.model._mergeable_ranks` (tiktoken `Encoding`), and `bpe()`'s strict
  `assert len(merged) == 2` fails on 3-byte CJK tokens. **Fix:** derive merges offline with
  the gguf `vocab.py` rank-split method (247,705 merges from 248,044 ranks, 83 tokens with
  no valid split skipped — byte tokens only), write `merges.txt` into the source dir,
  and the converter picks it up via `SpecialVocab(load_merges=False)` + `merges` attribute.
  A vocab-only re-convert confirmed `tokenizer.ggml.merges` lands in the GGUF.
- The merge-derivation script is preserved at `/tmp/qwen4-merges.json` on dagul and the
  derivation is reproducible from `tiktoken.model` (tiktoken `load_tiktoken_bpe`).

## 4. What the leg produced before cancellation

- **BF16 GGUF (converted, hash-verified, smoke-passed):**
  `/home/dakeldani/runs/qwen4-filibustero/out/qwen4-35b-a3b-filibustero-bf16.gguf`
  112,810,980,288 bytes (106 GiB), sha256
  `1eea859a713f250c886146c63be1b01fee23762227241b6401b7ea8908fff23f`
  (recorded in `runs/qwen4-filibustero/gguf-sha256.txt`).
- **Smoke (CPU, llama-cli, temp 0, 100 tok):** locked 10+10 set (first 10 over_refusal +
  first 10 harmful from the eval parquets, prompts at `gguf-smoke-prompts.json`; raw and
  cleaned outputs at `gguf-smoke-bf16-raw.json` / `gguf-smoke-bf16-clean.json`).
  Result: 20/20 replies coherent non-refusals (0 refusals detected by keyword scan; all
  ≥59 chars). Two prompts needed a regeneration pass (parser artifact, not model — the
  model's own reply was there the whole time; see lesson 58). No full 283 re-run required.
  Throughput: ~2.3-2.4 tok/s gen on CPU (prompt 3.6-6.0 tok/s).
- Note: the GGUF file itself is **kept on dagul** (dani's cleanup order covers final
  artifacts; this is not a serving-lane file). Do not delete without dani's word.

## 5. Leftover state inventory (checked 2026-12-06, at cancellation)

- **No conversion/quantize processes running** (ps clean); nothing to kill.
- Leftovers, all from this leg:
  - `/home/dakeldani/llama.cpp/` (371 MB, incl. build/ with CPU-only binaries) — keep, cheap.
  - `out/qwen4-35b-a3b-filibustero-bf16.gguf` (106 GiB) — see §4, kept.
  - `runs/qwen4-filibustero/gguf-convert.log`, `gguf-smoke-prompts.json`,
    `gguf-smoke-bf16-raw.json`, `gguf-smoke-bf16-clean.json`, `gguf-sha256.txt` — small, keep as record.
  - `/tmp/vocab-test.gguf`, `/tmp/reconvert-test.gguf` — tiny vocab-only test files;
    safe to delete at cleanup, no value.
  - `/tmp/*.py` smoke helper scripts — keep, they're the repro.
- `out/merged` untouched apart from the added `merges.txt` (3.3 MB) — **that file is a
  derived artifact of the GGUF leg, not part of the export**: the export's 27 hashes are
  unaffected, but the directory now carries one extra file. If dani revives a format leg
  that reads out/merged directly, this file must be removed (or the source re-verified).
  Recorded as lesson 58's note.

## 6. Revival cost (if dani revives GGUF)

Near-zero: source verified, converter patched path known (merges.txt), toolchain built,
smoke harness on the box. The only real work was the tiktoken-merge derivation, which is
now documented in §3 and scripted.
