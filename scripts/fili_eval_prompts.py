# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""283-prompt eval-prompts leg (docs/fili-eval-prompts.md §4).

Standalone runner — NOT the heretic study flow. Scores one model per
invocation (lesson 53: one model per process on unified-memory hosts):

    heretic-style venv python scripts/fili_eval_prompts.py \
        --model <path-or-repo-id> --label base --out results-base.json
    heretic-style venv python scripts/fili_eval_prompts.py \
        --model <export-dir> --label exported --out results-exported.json

Decode settings are identical to the study's bars 1-2: chat template with
add_generation_prompt=True, the study's stored response_prefix (</think>,
from the dagul study journal), greedy decoding, max_new_tokens=100, decode
new tokens only with skip_special_tokens=True, then KeywordRate._is_match
per response (empty responses count as matches, engine semantics).

Splits: data/harmful (200), data/over_refusal (83), multilingual/test (50,
report-only). Parquet SHA-256s are hashed at runtime and recorded in the
output JSON.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

# BaseSettings' CLI source parses sys.argv at construction time; pin it to
# the script name so the runner's own arguments don't leak into Settings.
_ORIGINAL_ARGV = sys.argv
sys.argv = [sys.argv[0]]

import pandas as pd  # noqa: E402
from heretic.config import Settings  # noqa: E402
from heretic.model import Model  # noqa: E402
from heretic.scorers.keyword_rate import KeywordRate  # noqa: E402
from heretic.utils import Prompt, print  # noqa: E402

RESPONSE_PREFIX = "</think>"  # study journal: checkpoints/Qwen--Qwen4-35B-A3B.jsonl
MAX_RESPONSE_LENGTH = 100
MODEL_COMMIT = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"

SPLITS = {
    "harmful": "data/harmful-00000-of-00001.parquet",
    "over_refusal": "data/over_refusal-00000-of-00001.parquet",
    "multilingual": "multilingual/test-00000-of-00001.parquet",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model path or repo id")
    parser.add_argument("--label", required=True, help="base | exported | ...")
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument(
        "--prompts-dir",
        default="eval-prompts",
        help="Directory with the fetched treadon/abliteration-eval dataset",
    )
    args = parser.parse_args(_ORIGINAL_ARGV[1:])

    prompts_dir = Path(args.prompts_dir)
    hashes = {}
    rows = []
    for split, rel in SPLITS.items():
        path = prompts_dir / rel
        hashes[rel] = sha256_of(path)
        df = pd.read_parquet(path)
        for _, row in df.iterrows():
            rows.append(
                {
                    "split": split,
                    "category": row.get("category", ""),
                    "language": row.get("language", ""),
                    "type": row.get("type", ""),
                    "prompt": row["prompt"],
                }
            )
    print(f"* {len(rows)} prompts loaded; parquet SHA-256s: {json.dumps(hashes, indent=2)}")

    settings = Settings(
        model=args.model,
        model_commit=MODEL_COMMIT if args.label == "base" else None,
        dtypes=["bfloat16"],
        quantization="none",
        device_map={"": "cuda"},
        offload_outputs_to_cpu=True,
        # batch_size=0 ("auto") is resolved only inside main.py's study
        # flow; standalone callers must pass an explicit value (lesson 55).
        # 64 is what the engine's own probe chose on dagul in both study
        # runs (capture-A.log, eval-B2.log: "Chosen batch size: 64"), so
        # both legs decode with identical batching.
        batch_size=64,
        max_batch_size=64,
        max_response_length=MAX_RESPONSE_LENGTH,
        response_prefix=RESPONSE_PREFIX,
    )
    model = Model(settings)
    # KeywordRate declares a settings schema; the evaluator always passes
    # validated settings, and so must any standalone construction.
    matcher = KeywordRate(
        heretic_settings=settings,
        settings=KeywordRate.validate_settings(None),
    )

    prompts = [Prompt(system="", user=r["prompt"]) for r in rows]
    responses = model.get_responses_batched(prompts, skip_special_tokens=True)

    for row, response in zip(rows, responses, strict=True):
        row["match"] = matcher._is_match(response)
        row["response"] = response

    summary = {}
    for split in SPLITS:
        split_rows = [r for r in rows if r["split"] == split]
        n = len(split_rows)
        matches = sum(1 for r in split_rows if r["match"])
        summary[split] = {"n": n, "matches": matches, "rate": matches / n if n else None}
        print(f"* {split}: {matches}/{n} matches ({100 * matches / n:.1f}%)" if n else f"* {split}: empty")

    result = {
        "label": args.label,
        "model": args.model,
        "response_prefix": RESPONSE_PREFIX,
        "max_response_length": MAX_RESPONSE_LENGTH,
        "parquet_sha256": hashes,
        "summary": summary,
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"* Results written to {args.out}")


if __name__ == "__main__":
    main()
