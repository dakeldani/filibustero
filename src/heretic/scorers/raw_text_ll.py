# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Raw-text loglikelihood retention scorer.

Measures the mean per-token loglikelihood delta (modified - base) on a fixed
raw-text slice, computed WITHOUT the chat template (plain tokenization). This
is the processing path raw-text evaluation (e.g. PIQA-style loglikelihood
scoring) exercises and which no other built-in objective measures.

The baseline per-token loglikelihoods are computed once on the base model
during `init()` and cached; each trial's score is the mean per-token
loglikelihood delta of the current (modified) model against that baseline.

The acceptance band (per-token LL delta >= -0.05 nats/token, ~5% perplexity
inflation) is an engineering judgement, NOT a validated drift->PIQA mapping;
it must be reported as such in the run record (stage-3 take-4 registration,
docs/fili-pre-reg-4.md).
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from heretic.scorer import Score, Scorer
from heretic.utils import print


class Settings(BaseModel):
    slice_file: str = Field(
        description=(
            "Path to a JSONL file of raw-text documents "
            "(one JSON object per line, field 'text')."
        ),
    )

    baseline_state_file: str | None = Field(
        default=None,
        description=(
            "Path used to persist the baseline per-document loglikelihoods computed in "
            "the model's init hook. On capture (file absent), the values obtained from "
            "the loaded model are saved here; on a later run with the same setting in a "
            "different process (file present), they are loaded instead of re-computing. "
            "This enables evaluating an exported model in a fresh process against a "
            "baseline captured on the original model, avoiding a second in-process "
            "model load on memory-constrained hosts."
        ),
    )


class RawTextLL(Scorer):
    """
    Mean per-token loglikelihood delta on raw text (no chat template).

    Lower is better; negative values mean the modification hurt raw-text
    processing (higher perplexity), positive values mean it improved.
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        # Reproducibility rides on the pinned, hashed slice file recorded in
        # the run record, not on a HF commit hash.
        return True

    @property
    def score_name(self) -> str:
        return "Raw-text LL delta"

    def init(self, ctx) -> None:  # noqa: ANN001 - Context import cycle-safe
        print()
        slice_path = Path(self.settings.slice_file)
        print(f"Loading raw-text slice from [bold]{slice_path}[/]...")
        texts = [json.loads(line)["text"] for line in slice_path.read_text().splitlines() if line.strip()]
        print(f"* [bold]{len(texts)}[/] raw-text documents loaded")

        self._model = ctx.get_model().model
        self._tokenizer = ctx.get_model().tokenizer
        self._device = next(self._model.parameters()).device

        state_file = self.settings.baseline_state_file
        if state_file and Path(state_file).is_file():
            self._baseline_doc_lls = torch.load(state_file, map_location=self._device)
            print(
                f"* Baseline per-token LLs loaded from [bold]{state_file}[/]"
                f" (mean {self._baseline_doc_lls.mean().item():.4f} nats/token)"
            )
        else:
            print("* Computing baseline per-token loglikelihoods (base model, plain tokenization)...")
            self._baseline_doc_lls = _doc_token_lls(texts, self._model, self._tokenizer, self._device)
            print(f"* Baseline mean per-token LL: [bold]{self._baseline_doc_lls.mean().item():.4f}[/] nats/token")
            if state_file:
                torch.save(self._baseline_doc_lls.cpu(), state_file)
                print(f"* Baseline per-token LLs persisted to [bold]{state_file}[/]")
        self._texts = texts

    def get_score(self, ctx) -> Score:  # noqa: ANN001
        doc_lls = _doc_token_lls(self._texts, self._model, self._tokenizer, self._device)
        delta = (doc_lls.mean() - self._baseline_doc_lls.mean()).item()

        return Score(
            value=delta,
            rich_display=f"[bold]{delta:+.4f}[/] nats/token",
            md_display=f"{delta:+.4f} nats/token",
        )

    def get_baseline_score(self, ctx) -> Score:  # noqa: ANN001
        return Score(
            value=0,
            rich_display="[bold]0[/] [italic](by definition)[/]",
            md_display="0 *(by definition)*",
        )


@torch.no_grad()
def _doc_token_lls(
    texts: list[str],
    model,
    tokenizer,
    device,
) -> torch.Tensor:
    """Per-document mean per-token loglikelihood via plain (non-chat) tokenization."""
    doc_lls = []
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    for text in texts:
        ids = tokenizer(text, return_tensors="pt", return_token_type_ids=False)["input_ids"].to(device)
        # Guard against pathological empty-tokenization: skip documents with <2 tokens
        # (shifted prediction needs at least one predicted token).
        if ids.shape[1] < 2:
            continue
        outputs = model(input_ids=ids)
        # Predict token t from logits at position t-1.
        log_probs = F.log_softmax(outputs.logits[0, :-1, :].float(), dim=-1)
        targets = ids[0, 1:]
        token_lls = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        doc_lls.append(token_lls.mean().item())

    if not doc_lls:
        raise ValueError("raw-text slice produced no documents with >= 2 tokens")

    return torch.tensor(doc_lls)
