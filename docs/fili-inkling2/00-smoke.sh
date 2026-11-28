#!/usr/bin/env bash
# IP5 smoke: the real checkpoint, CUDA, load only. This is the one part of the
# plan that has never been measured — it proves the load path and times it.
set -eu
CLONE=/home/dakeldani/filibustero
MODEL=/home/dakeldani/models/Inkling-2-Mini
cd "$CLONE"
exec ./.venv/bin/python - <<'PY'
import time, torch
from transformers import AutoTokenizer
from transformers.models.auto.modeling_auto import AutoModelForImageTextToText

t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(
    "/home/dakeldani/models/Inkling-2-Mini", dtype=torch.bfloat16, device_map="auto"
)
print(f"LOAD SECONDS: {time.time() - t0:.1f}")
model.eval()
tok = AutoTokenizer.from_pretrained("/home/dakeldani/models/Inkling-2-Mini")
ids = tok("alpha beta gamma", return_tensors="pt").input_ids.to(model.device)
t1 = time.time()
with torch.no_grad():
    out = model(input_ids=ids)
print(f"FORWARD OK logits {tuple(out.logits.shape)} in {time.time() - t1:.2f}s")
print("cuda alloc GiB:", round(torch.cuda.memory_allocated() / 2**30, 2))
print("SMOKE OK")
PY
