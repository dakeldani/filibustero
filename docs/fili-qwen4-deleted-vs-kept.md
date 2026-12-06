# Qwen4 filibus stage-6 — deleted-vs-kept record (EXECUTED)

Executed by Himagsik, 2026-12-06 ~23:00Z, on dagul (`dakeldani@192.168.50.34`),
per dani's go **"Agree with recommendation."** (verbatim, 2026-12-06) covering
sections **D+E+F only** of `docs/fili-qwen4-cleanup-plan.md` @ `73165aa`. The
FLAGGED tooling (llama.cpp, exllamav3 dirs, shared dataset caches) was **not**
in the recommendation and was **kept**. No GPU, no serving lanes, no branch
switch, no pushes. Plan of record: `73165aa` on `fili/qwen4-convert`; stage-3
record `docs/fili-qwen4-stage3-receipt.md` @ `1383caf` (`fili/qwen4-engine`).

## Pre-delete gate (re-verified before anything went)

- `out/merged` vs `export-sha256.txt`: **OK=27 BAD=0** (all 27 files).
- banked GGUF vs `gguf-sha256.txt`: **OK** (`1eea859a…`).

Both kept artifacts intact → deletion proceeded.

## What went (hard-deleted, no archive — dani's decommissioning rule)

### D — re-downloadable base weights (Qwen4-35B-A3B @ `c06f0c19…`)

- **33 shard blobs** removed from the central store
  `~/.cache/huggingface/hub/blobs/<2-char>/<digest>`:
  **113,646,722,552 B = 105.84 GiB** (sum of the recorded shard sizes; sizes
  1.65–3.72 GiB, uniform ~3.0 GiB shards + one partial last shard).
- Per-shard content SHA-256: the 33 aliases recorded in plan §D — confirmed
  true content hashes by spot-check (`sha256sum` of `hub/blobs/ec/ec6e913f…`
  = `04315039a4bf…` = the recorded alias for `model-00004`).
- `models--Qwen--Qwen4-35B-A3B/` model dir (symlinks + small real metadata):
  **~11 MiB** (`du -sh`).
- Provenance: pinned commit `c06f0c19d9411aba77f8d5948f69ae825c7161cb`
  (apache-2.0); re-download reproduces the bytes exactly.

### E — eval intermediates + agent working files (run dir)

23 files + the empty `offload/` dir, **896,088 B** total. Per-file SHA-256 as
recorded in plan §E. Superseded by the kept evidence (below) or re-downloadable;
findings preserved in the receipt's deviations section:

`eval-B.log`, `eval-run.log`, `eval-run-r3.log` … `eval-run-r7.log`,
`study-run.log`, `export-run.log`, `repro-A.log`, `repro-B.log`,
`repro-load.py`, `load-smoke.log`, `load-smoke2.log`, `load-smoke3.log`,
`load-smoke4.log`, `load_smoke.py`, `load-test.log`, `memsampler.log`,
`base-download.log`, `wikitext-val-slice.jsonl`,
`checkpoints/Qwen--Qwen4-35B-A3B.jsonl.bak-20261205-export`,
`checkpoints/Qwen--Qwen4-35B-A3B.jsonl.bak2-20261205`, `offload/` (empty).

### F — /tmp leftovers

`/tmp/vocab-test.gguf` (5,849,542 B) + `/tmp/reconvert-test.gguf`
(10,940,282 B) = **16,789,824 B**.

### Total deleted

**≈ 113,675,942,800 B ≈ 105.9 GiB** (shards 105.84 GiB + model-dir metadata
~11 MiB + E 0.85 MiB + F 16 MiB).

## Bytes actually freed (measured)

| Measure | Before | After | Δ |
|---|---|---|---|
| `df -h /` used | 1.5T (42%) | 1.4T (39%) | ~100 GiB at df granularity |
| `df -h /` free | 2.1T | 2.2T | +~100 GiB |
| `du -sh hub/blobs` | 108G | 1.3G | **~106.7 GiB** |
| `du -sh runs/qwen4-filibustero` | 212G | 212G | 0 (out/ untouched) |

Precise shard reclaim **113,646,722,552 B (105.84 GiB)** vs the **~106 GiB**
plan estimate — **on target** (delta is du/df rounding).

## What stayed and why (plan §A/§B/§C — all intact)

- **Delivered weight + integrity:** `out/merged/` (106G, 27 files) and
  `export-sha256.txt`; banked GGUF `out/qwen4-35b-a3b-filibustero-bf16.gguf`
  (112,810,980,288 B, `1eea859a…`) + `gguf-sha256.txt`.
- **NVFP4 pre-stage:** commit `d18cac6` (recipe + leg script + pinned vLLM
  image digest, image not pulled) + `gguf-smoke-prompts.json`,
  `gguf-smoke-bf16-clean.json`, `gguf-smoke-bf16-raw.json`, `gguf-convert.log`.
- **Receipt-cited evidence:** `results-283-base.json`, `results-283-exported.json`,
  `eval-B2.log`, `eval-283-base.log`, `eval-283-exported.log`, `capture-A.log`,
  `kl-baseline.pt`, `ll-baseline.pt`, the live study journal
  `checkpoints/Qwen--Qwen4-35B-A3B.jsonl`, `eval-prompts/` +
  `eval-prompts-sha256.txt`, and the three run configs (`qwen4-study.toml`,
  `qwen4-eval.toml`, `qwen4-eval-2proc.toml`).
- **FLAGGED tooling (kept, dani's scope):** `llama.cpp` (371M),
  `exllamav3-fork-main` (1.8G), `exllamav3-quant` (12M), shared dataset caches
  (~308K).
- **Out of scope, untouched:** `runs/take4` (50G), `runs/inkling2-abliteration`
  (148G), `models/` (58G).

## Post-delete verification

- `out/merged` vs `export-sha256.txt`: **OK=27 BAD=0**.
- banked GGUF vs `gguf-sha256.txt`: **OK**.
- run dir: 21 entries, 212G (only kept artifacts remain).

## Deviations from the plan

1. **Method (scope unchanged):** the base weights' real bytes were in the
   shared central store `hub/blobs`, not the per-model dir — `rm -rf
   models--Qwen--Qwen4-35B-A3B` freed only the 11 MiB of symlinks. A second
   pass deleted the 33 shard blobs from `hub/blobs` by identity (exactly 33
   files >1 GiB = the shard count; every other model metadata-only; content-hash
   spot-check confirmed the aliases are true SHA-256). Same files, same D/E/F
   scope — different mechanism. Recorded as lesson **61**.
2. **FLAGGED tooling kept** (llama.cpp, exllamav3 dirs, dataset caches) — not in
   D+E+F, per dani's "Agree with recommendation."
3. Orphaned small metadata blobs (<1 MiB) may remain in `hub/blobs` —
   negligible, harmless, not worth the risk of mis-deleting a shared blob.

## Provenance

Executed read-then-delete by Himagsik; plan `73165aa`; go = dani's "Agree with
recommendation."; pre- and post-delete manifest re-verification both 27/27 +
GGUF OK. Saliksik verifies this list non-author before stage 6 passes.

## Verified by Saliksik (non-author), 2026-12-06

Independent verification of this record + lesson 61 against plan `73165aa`
and dagul's live state, read-only over ssh:

- **Record vs plan, section-by-section: MATCH.** D (33 shard blobs + model
  dir), E (23 files + empty `offload/`), F (2 /tmp files) — every deleted
  path in the record is in the plan's hard-delete lists; FLAGGED tooling and
  out-of-scope dirs correctly absent. Freed bytes reconcile exactly:
  113,646,722,552 (shards) + 896,088 (E) + 16,789,824 (F) + ~11 MiB
  (model-dir metadata) ≈ 113,675,942,800 B ≈ 105.9 GiB.
- **dagul live state re-checked:** `hub/blobs` 1.3G with 0 files >1 GiB;
  `df -h /` 39% used; `models--Qwen--Qwen4-35B-A3B` gone; /tmp
  vocab/reconvert test GGUFs and both stale journal `.bak` files gone; run
  dir 21 entries; `eval-prompts/` holds the 3 parquet entries.
- **My own re-hash (independent of the executor's runs):** `out/merged` vs
  `export-sha256.txt` — **27/27 OK** (per-file size + SHA-256 loop); banked
  GGUF vs `gguf-sha256.txt` — OK; all **19 kept evidence files** (sections
  A/B/C: both manifests, smoke records, 283 results, eval-B2/283/capture
  logs, `kl-baseline.pt`, `ll-baseline.pt`, journal, prompt-hash record,
  3 configs) match the plan's recorded SHA-256s.
- **Lesson 61 claims match** the plan's §D alias table and the observed
  post-state (symlink-dir vs central-blob mechanism; exactly 33 files >1 GiB;
  content-hash spot-check).
- Non-blocking nits, not introduced by this commit: the lessons file carries
  a pre-existing duplicate number (two distinct lesson 51 entries, lines
  394/422 at `610245e`); and the export manifest is 3-column (size hash
  name), so a raw `sha256sum -c` errors on it — the OK=27 outcome is verified
  true by the loop above, but any tooling must parse the 3-column form.

**Verdict: PASS.** Verified against commit `610245e` on `fili/qwen4-convert`
(local, no push) — Saliksik, 2026-12-06.