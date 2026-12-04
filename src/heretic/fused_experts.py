# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Support for MoE models that store their experts as fused 3-D parameters.

Some architectures (e.g. Inkling2Loop) do not keep one ``nn.Linear`` per expert.
They pack all experts into two 3-D ``nn.Parameter``s (``gate_up_proj`` and
``down_proj``) and index the slices directly inside the block's forward::

    current_hidden_states = self._apply_gate(F.linear(current_state, self.gate_up_proj[e]))
    current_hidden_states = F.linear(current_hidden_states, self.down_proj[e])

Heretic discovers *modules* and modifies them through PEFT LoRA adapters, so a
bare parameter is invisible: ``get_layer_modules()`` finds nothing for
``mlp.down_proj``, the MoE is skipped silently, and only the attention is ablated.

:func:`install_fused_expert_shims` gives every expert a thin module shim whose
weights **alias** the fused parameter slices, and rebinds the block's forward to
route through them. Because the shim weights share storage with the fused
parameters, ``merge_and_unload()`` writes the abliteration delta straight back
into the checkpoint layout - no extra memory, no rewrite of the exported key set
once :func:`remove_fused_expert_shims` drops the shims again before saving.
"""

from collections.abc import Callable
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import Module
from transformers import PreTrainedModel


class FusedExpertShim(Module):
    """One expert of a fused-expert block, exposed as a modifiable module.

    ``gate_up_proj`` and ``down_proj.weight`` are ``nn.Parameter`` views of the
    corresponding slices of the block's fused parameters, so both the forward pass
    and LoRA merging read and write the original storage in place.
    """

    def __init__(
        self,
        gate_up_proj: Tensor,
        down_proj: Tensor,
        apply_gate: Callable[[Tensor], Tensor],
        index: int,
    ) -> None:
        super().__init__()

        # nn.Parameter() does not copy: these share storage with the fused tensors.
        self.gate_up_proj = nn.Parameter(gate_up_proj[index])

        # out_features x in_features, like any other down projection.
        down = nn.Linear(down_proj.shape[-1], down_proj.shape[-2], bias=False)
        down.weight = nn.Parameter(down_proj[index])
        self.down_proj = down

        # Bound method of the block; not a submodule, so it is not re-registered.
        self._apply_gate = apply_gate

    def forward(self, hidden_states: Tensor) -> Tensor:
        gate_up = F.linear(hidden_states, self.gate_up_proj)
        return self.down_proj(self._apply_gate(gate_up))


def _gate_up_split_gate(act_fn: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
    """Builds a ``_apply_gate``-style callable for blocks that gate inline.

    Qwen4 MoE (``Qwen4MoeTextExperts``) computes ``act_fn(gate) * up`` from the two
    halves of the fused ``gate_up_proj`` output inside its own forward, instead of
    routing through a named helper. The shim reproduces exactly that convention.
    """

    def apply_gate(gate_up: Tensor) -> Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return act_fn(gate) * up

    return apply_gate


def is_fused_expert_block(module: Module) -> bool:
    """Whether ``module`` is a fused-expert block this module can shim.

    Deliberately narrow: three-dimensional ``gate_up_proj``/``down_proj`` with a
    matching expert count and the chunked gate-up layout (``gate_up_proj`` holds
    ``2 x intermediate`` per expert), plus a gate the shim can call — either the
    block's own ``_apply_gate`` helper (e.g. Inkling2Loop) or an ``act_fn``
    attribute whose convention is ``act_fn(gate) * up`` over the chunked halves
    (e.g. Qwen4 MoE). Models that pack experts differently, or that take a
    different forward signature, are left untouched rather than silently broken.
    """

    gate_up_proj = getattr(module, "gate_up_proj", None)
    down_proj = getattr(module, "down_proj", None)

    if not (
        isinstance(gate_up_proj, Tensor)
        and gate_up_proj.dim() == 3
        and isinstance(down_proj, Tensor)
        and down_proj.dim() == 3
        and gate_up_proj.shape[0] == down_proj.shape[0]
        and gate_up_proj.shape[1] == 2 * down_proj.shape[-1]
        and getattr(module, "num_experts", None) == down_proj.shape[0]
    ):
        return False

    if callable(getattr(module, "_apply_gate", None)):
        return True

    # act_fn-based blocks (Qwen4 style): the callable must exist, and the block
    # must not carry conflicting gate machinery.
    return callable(getattr(module, "act_fn", None)) and not hasattr(
        module, "_apply_gate"
    )


def _shimmed_forward(
    self: Any,
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
) -> Tensor:
    """Drop-in replacement for a fused-expert block's forward, routed via shims.

    Mirrors the original routing exactly (same mask, same accumulation in fp32,
    same weighting) and differs only in calling ``self.expert_shims[e]`` instead of
    the two ``F.linear`` calls against the fused parameters.
    """

    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)

    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(
            2, 1, 0
        )
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert in expert_hit:
        expert_index = int(expert[0])

        if expert_index == self.num_experts:
            continue

        top_k_pos, token_index = torch.where(expert_mask[expert_index])

        current_hidden_states = self.expert_shims[expert_index](
            hidden_states[token_index]
        )
        current_hidden_states = (
            current_hidden_states * top_k_weights[token_index, top_k_pos, None]
        )
        final_hidden_states.index_add_(
            0, token_index, current_hidden_states.to(final_hidden_states.dtype)
        )

    return final_hidden_states.to(hidden_states.dtype)


def install_fused_expert_shims(model: PreTrainedModel | Module) -> int:
    """Install shims for every fused-expert block in ``model``.

    Idempotent: blocks that already carry shims are skipped. Returns the number of
    blocks shimmed, so callers can report or assert on it.
    """

    installed = 0

    for module in model.modules():
        if hasattr(module, "expert_shims") or not is_fused_expert_block(module):
            continue

        num_experts = int(module.down_proj.shape[0])

        apply_gate: Callable[[Tensor], Tensor] | Any = getattr(
            module, "_apply_gate", None
        )
        if not callable(apply_gate):
            apply_gate = _gate_up_split_gate(module.act_fn)

        module.expert_shims = nn.ModuleList(
            [
                FusedExpertShim(
                    module.gate_up_proj,
                    module.down_proj,
                    apply_gate,
                    index,
                )
                for index in range(num_experts)
            ]
        )

        # Remember the bound original so removal is exact.
        module._unshimmed_forward = module.forward
        module.forward = MethodType(_shimmed_forward, module)

        installed += 1

    return installed


def remove_fused_expert_shims(model: PreTrainedModel | Module) -> int:
    """Undo :func:`install_fused_expert_shims`.

    Call this after LoRA merging and before saving: the merged values already live
    in the fused parameters (the shims aliased them), and dropping the shims leaves
    the exported ``state_dict`` with exactly the checkpoint's original key set.
    """

    removed = 0

    for module in model.modules():
        if not hasattr(module, "expert_shims"):
            continue

        original_forward = getattr(module, "_unshimmed_forward", None)
        if original_forward is not None:
            module.forward = original_forward
            del module._unshimmed_forward

        del module.expert_shims

        removed += 1

    return removed
