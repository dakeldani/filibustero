#!/usr/bin/env bash
# After-measurement: the EXPORTED model, scored against the base with the same
# scorers and the same seed. Base is loaded first (baseline logits are cached),
# then reloaded as the evaluated model — one model resident at a time.
set -eu
CLONE=/home/dakeldani/filibustero
MODEL=/home/dakeldani/models/Inkling-2-Mini
RUNDIR=/home/dakeldani/runs/inkling2-abliteration
export HERETIC_CONFIG_FILE="$RUNDIR/config.toml"

cd "$CLONE"
exec ./.venv/bin/heretic "$MODEL" \
  --evaluate-model "$RUNDIR/out/merged" \
  2>&1 | tee "$RUNDIR/after.log"
