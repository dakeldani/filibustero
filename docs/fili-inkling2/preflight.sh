#!/usr/bin/env bash
# Run this BEFORE asking for the lane window: every check here is safe while the
# lane serves (CPU / disk / files only).
set -u
RUNDIR=/home/dakeldani/runs/inkling2-abliteration
CLONE=/home/dakeldani/filibustero
MODEL=/home/dakeldani/models/Inkling-2-Mini
fail=0
say() { printf '%-34s %s\n' "$1" "$2"; }

say "clone head" "$(git -C "$CLONE" log --oneline -1)"
say "clone clean" "$(test -z "$(git -C "$CLONE" status --porcelain)" && echo yes || echo NO)"
say "model dir" "$(du -sh "$MODEL" 2>/dev/null | cut -f1) at $MODEL"
say "torch" "$($CLONE/.venv/bin/python -c 'import torch;print(torch.__version__, "cuda", torch.version.cuda)' 2>&1 | tail -1)"
say "transformers" "$($CLONE/.venv/bin/python -c 'import transformers;print(transformers.__version__)' 2>&1 | tail -1)"
say "datasets cached" "$(ls ~/.cache/huggingface/datasets 2>/dev/null | wc -l) entries"
say "disk free /home" "$(df -h /home | awk 'NR==2{print $4}')"
say "rundir" "$(test -d "$RUNDIR" && echo exists || echo MISSING)"

echo
echo "--- lane state (informational: expected UP before the window) ---"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader || true
pgrep -af dsgb10_rank | head -4
free -g | sed -n 2p

echo
echo "--- after the lane is stopped, these must hold ---"
cat <<'TXT'
  pgrep -af dsgb10_rank            -> no output
  nvidia-smi --query-compute-apps  -> no output
  free -g                          -> available ~110 GiB
TXT
exit $fail
