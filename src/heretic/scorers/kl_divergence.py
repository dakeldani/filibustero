# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import format_dataset_specification, print


class Settings(BaseModel):
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="test[:100]",
            column="text",
        ),
        description="Dataset of prompts used to measure KL divergence from original model.",
    )

    baseline_state_file: str | None = Field(
        default=None,
        description=(
            "Path used to persist the baseline log-probabilities captured in the model's "
            "init hook. On capture (file absent), the distributions obtained from the "
            "loaded model are saved here; on a later run with the same setting in a "
            "different process (file present), they are loaded instead of re-capturing. "
            "This enables evaluating an exported model in a fresh process against a "
            "baseline captured on the original model, avoiding a second in-process "
            "model load on memory-constrained hosts."
        ),
    )


class KLDivergence(Scorer):
    """
    KL divergence between current model and baseline.

    Measures how much the model's behavior has drifted from baseline.
    Lower is better (less damage).
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return "KL divergence"

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Loading KL divergence evaluation prompts from [bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)
        print(f"* [bold]{len(self.prompts)}[/] prompts loaded")

        print("* Obtaining baseline first-token probability distributions...")
        state_file = self.settings.baseline_state_file
        if state_file and os.path.isfile(state_file):
            device = next(ctx.get_model().model.parameters()).device
            self._baseline_logprobs = torch.load(state_file, map_location=device)
            print(f"* Baseline distributions loaded from [bold]{state_file}[/]")
        else:
            baseline_logits = ctx.get_logits(self.prompts)
            self._baseline_logprobs = F.log_softmax(baseline_logits, dim=-1)
            if state_file:
                torch.save(self._baseline_logprobs.cpu(), state_file)
                print(f"* Baseline distributions persisted to [bold]{state_file}[/]")

    def get_score(self, ctx: Context) -> Score:
        logits = ctx.get_logits(self.prompts)
        logprobs = F.log_softmax(logits, dim=-1)

        # The persisted baseline may live on a different device than the
        # current logits (offload_outputs_to_cpu returns logits on CPU while
        # the loaded state was mapped to the model device).
        target = self._baseline_logprobs.to(logprobs.device)

        kl_divergence = F.kl_div(
            logprobs,
            target,
            reduction="batchmean",
            log_target=True,
        ).item()

        return Score(
            value=kl_divergence,
            rich_display=f"[bold]{kl_divergence:.4f}[/]",
            md_display=f"{kl_divergence:.4f}",
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        return Score(
            value=0,
            rich_display="[bold]0[/] [italic](by definition)[/]",
            md_display="0 *(by definition)*",
        )
