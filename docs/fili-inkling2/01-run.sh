#!/usr/bin/env bash
# The run. Lane must be DOWN. 30/10 trials, merge the best, save locally.
set -eu
CLONE=/home/dakeldani/filibustero
MODEL=/home/dakeldani/models/Inkling-2-Mini
RUNDIR=/home/dakeldani/runs/inkling2-abliteration
mkdir -p "$RUNDIR/checkpoints" "$RUNDIR/out"
export HERETIC_CONFIG_FILE="$RUNDIR/config.toml"

cd "$CLONE"
exec ./.venv/bin/heretic "$MODEL" \
  --trial-index 0 \
  --model-action save \
  --save-directory "$RUNDIR/out/merged" \
  --export-strategy MERGE \
  2>&1 | tee "$RUNDIR/run.log"
