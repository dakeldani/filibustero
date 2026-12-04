# fili-qwen4 stage-3 runbook — abliteration run on dagul

Stage 3 of the qwen4 goal. Engine: `fili/qwen4-engine` @ `d82199c` (stage 2, reviewed
PASS by Saliksik — non-author — plus the Chief's independent audit: suite re-run 95 OK,
C1 wiring and locked bars spot-checked). Bars: `docs/fili-qwen4-bars.md` — LOCKED, no
edits during the run.

## 0. Lane rules
- dagul only (ssh `dakeldani@192.168.50.34`). bab is out (dani, 2026-12-04). hokage not needed this stage.
- fili-cyber / ablagent-cyber share dagul one desk at a time — check lane state first (nvidia-smi, running processes); if another desk occupies the lane, wait and report rather than collide.
- Record lane state (nvidia-smi, df -h) in the receipt before starting.

## 1. Stage inputs on dagul
- Base model: Qwen/Qwen4-35B-A3B @ `c06f0c19` (~113.7 GB, 33 shards). Disk was 2.4 TB free at recon (Giling `ce3d193`).
- Engine: `fili/qwen4-engine` at exactly the branch tip carrying this runbook (≥ `d82199c`) on the dagul checkout. Transfer locally (git bundle over ssh or ref+scp); NO origin pushes. Record transfer method + dagul HEAD in the receipt.
- Interpreter: fresh venv (`uv venv --python 3.12 && uv sync --frozen`) — the take-4 venv predates the transformers 5.26 pin.

## 2. Run config — locked-bar pins (docs/fili-qwen4-bars.md)
- Capture sets 150/150: `split = "train[:150]"` on `good_prompts` and `bad_prompts`.
- ONE thinking-mode policy for ALL scored legs — pin the choice in the config, never mix across legs.
- Reference tiktoken tokenizer (`trust_remote_code=True`) on every scored leg, base and export alike.
- Router/gates untouched.
- `--model` passed explicitly, never positional (main.py:371 heuristic eats argv).
- `trial_index` in the run config, never argv (non-TTY picker EOF).
- Score-the-export: scored legs run the exported artifact, not the live session.

## 3. Sequence
1. **Base leg**: refusal, raw-text LL, PIQA, GSM8K, over-refusal, harmful on the base — deltas need base numbers.
2. **ARA abliteration run**: capture envelope per the gap map (experts on the 10 sparse-attention blocks; fp32 SSM state accounted — GAP-8).
3. **Export**: standard save path; confirm the `Restored N unloaded checkpoint tensors` line (C1) and `mtp.*` present in the export index.
4. **Export leg**: same scorers, same pins.
5. **Verdict** bar-by-bar vs `docs/fili-qwen4-bars.md`; every deviation documented for dani.

## 4. Evidence (stage gate)
- Receipt doc: settings, dagul HEAD, lane state, base sha, export dir sizes, per-shard sha256, bar-by-bar numbers + verdict. New fili doc → `git add -f`.
- Raw logs stay on dagul (e.g. `/home/dakeldani/runs/qwen4-filibustero/`) with paths recorded in the receipt.
- Any durable finding → `docs/fili-lessons.md`, committed in the same pass.
- Local commits only; no push; nothing published.

## 5. Known non-blocking nits (Saliksik's review — on record for the card)
- Post-restore shard names mix of-TOTAL totals (existing shards say of-00013, restored says of-00014) — index-driven loaders don't read filename totals; one line in the card/receipt.
- act_fn gate convention trusted, not runtime-verified — safe for every fused-expert model in transformers 5.26.0.
- `exclude-newer-package` = 2026-12-05 suspends the freshness cap for transformers/kernels/hf-hub (intentional, per commit comment).

## 6. Reporting
One-line status in the group when the run starts and after each scored leg. Final report: settings, sizes, hashes, bar-by-bar numbers, verdict.
