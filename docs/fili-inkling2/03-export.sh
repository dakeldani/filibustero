#!/usr/bin/env bash
# Stage-3 completion run: merged re-score of the top 3 + export of Pareto
# index 0 + after-measurement, from the finished study journal.
#
# Why index 0: with the merged re-score completing this time, sorted_trials is
# re-ranked by MERGED scores before --trial-index applies. Pareto index 0 by
# merged values is expected to be log trial 4 (1/100 refusals, KL 0.0505 live),
# inside the pre-registered bars; index 0 by live values was log trial 13
# (KL 12.72, over the bar) — only reachable if the re-score dies again.
# Post-hoc check after the run: read out/merged/config.toml + reproduce.json,
# confirm the exported trial and its numbers against the §5 bars; if the
# exported trial busts a bar, re-export with the corrected index (~5 min).
#
# Lane must be DOWN (dani's window). Run detached (lesson 29):
#   setsid nohup bash 03-export.sh >/dev/null 2>&1 &
set -eu
CLONE=/home/dakeldani/filibustero
MODEL=/home/dakeldani/models/Inkling-2-Mini
RUNDIR=/home/dakeldani/runs/inkling2-abliteration
export HERETIC_CONFIG_FILE="$RUNDIR/config.toml"

cd "$CLONE"
exec ./.venv/bin/heretic --model "$MODEL" \
  --trial-index 0 \
  --model-action save \
  --save-directory "$RUNDIR/out/merged" \
  --export-strategy MERGE \
  2>&1 | tee -a "$RUNDIR/run.log"

# 02-after.sh then measures the EXPORTED model against the base (same scorers,
# same seed); its after.log is the exported-model verdict evidence.
bash "$RUNDIR/02-after.sh"
