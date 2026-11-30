#!/usr/bin/env bash
# Stage-3 completion run (variant): export Pareto index 1 (log trial 4)
# directly, skipping the top-3 merged re-score.
#
# Why: the merged re-score OOMs deterministically at trial 4's full model
# reload (52% weight load, kernel OOM 21:20:53 CT and 22:51:37 CT, same
# point, same ~396 GB total-vm profile) — the second re-score runs in a
# process that already loaded the model once, and the purge+reload does not
# free enough headroom on the 123 GB unified pool. Trial 4 (1/100 refusals,
# KL 0.0505 live) is the expected Pareto winner by merged sort anyway
# (trial 13's merged KL 13.98 is over the bar), so the export does not need
# the re-score to pick it. The after-measurement (02-after.sh) scores the
# exported model directly — that is the verdict evidence.
#
# Lane must be DOWN (dani's window). Run detached (lesson 29).
set -eu
CLONE=/home/dakeldani/filibustero
MODEL=/home/dakeldani/models/Inkling-2-Mini
RUNDIR=/home/dakeldani/runs/inkling2-abliteration
export HERETIC_CONFIG_FILE="$RUNDIR/config.toml"

cd "$CLONE"
./.venv/bin/heretic --model "$MODEL" \
  --trial-index 1 \
  --n-merged-score-trials 0 \
  --model-action save \
  --save-directory "$RUNDIR/out/merged" \
  --export-strategy MERGE \
  2>&1 | tee -a "$RUNDIR/run.log"

# 02-after.sh then measures the EXPORTED model against the base (same scorers,
# same seed); its after.log is the exported-model verdict evidence.
bash "$RUNDIR/02-after.sh"
