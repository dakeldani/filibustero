# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Offline tests for PEFT-target resolution.

`apply_lora` puts every discovered module's qualified name into
`LoraConfig(target_modules=...)`, and PEFT only accepts leaf types. Inkling's
`self_attn.o_proj` is a wrapper module with a two-argument forward, so PEFT raises
`ValueError: Target module ... is not supported` and no trial can start at all.

No download and no GPU: the model is built in-process.
"""

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from torch import Tensor, nn

from heretic.model import Model, unwrap_peft_target

HIDDEN = 8


class _GatedOutputProjection(nn.Module):
    """Stand-in for ``Inkling2LoopGatedOutputProjection``."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.linear = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, attn_output: Tensor, hidden_states: Tensor) -> Tensor:
        gate = torch.sigmoid(self.gate_proj(hidden_states))
        return cast(Tensor, self.linear(attn_output * gate))


class _Unwrappable(nn.Module):
    """A non-Linear with no inner projection PEFT could use."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False)


class _PeftWrappedLinear(nn.Module):
    """Stand-in for PEFT's wrapped Linear (peft.tuners.lora.layer.Linear).

    PEFT 0.21 no longer subclasses torch.nn.Linear, so the inner projection is
    recognized by its ``base_layer`` attribute, not by class.
    """

    def __init__(self) -> None:
        super().__init__()
        self.base_layer = nn.Linear(HIDDEN, HIDDEN, bias=False)


class _Layer(nn.Module):
    def __init__(self, wrapped: bool) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = (
            _GatedOutputProjection()
            if wrapped
            else nn.Linear(HIDDEN, HIDDEN, bias=False)
        )
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)


class _TinyModel(nn.Module):
    def __init__(self, wrapped: bool) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        inner = nn.Module()
        inner.layers = nn.ModuleList([_Layer(wrapped), _Layer(wrapped)])
        self.model = inner


def _build_model(wrapped: bool) -> Model:
    model = Model.__new__(Model)
    model.model = cast(Any, _TinyModel(wrapped))
    model.tokenizer = cast(Any, None)
    model.settings = cast(Any, SimpleNamespace())
    return model


class UnwrapPeftTargetTests(unittest.TestCase):
    def test_unwraps_a_wrapped_projection(self) -> None:
        wrapper = _GatedOutputProjection()
        self.assertIs(unwrap_peft_target(wrapper), wrapper.linear)

    def test_leaves_a_linear_alone(self) -> None:
        linear = nn.Linear(HIDDEN, HIDDEN)
        self.assertIs(unwrap_peft_target(linear), linear)

    def test_leaves_a_non_linear_without_inner_projection_alone(self) -> None:
        module = _Unwrappable()
        self.assertIs(unwrap_peft_target(module), module)

    def test_unwraps_a_peft_wrapped_projection(self) -> None:
        # After apply_lora the inner projection is peft's Linear, not torch's;
        # the wrapper must still resolve to it (base_layer is the PEFT marker).
        wrapper = _GatedOutputProjection()
        wrapper.linear = cast(Any, _PeftWrappedLinear())
        self.assertIs(unwrap_peft_target(wrapper), wrapper.linear)


class DiscoveryYieldsPeftTargetsTests(unittest.TestCase):
    def test_wrapped_o_proj_resolves_to_the_inner_linear(self) -> None:
        model = _build_model(wrapped=True)
        layer = model.model.model.layers[0]

        modules = model.get_layer_modules(0)["attn.o_proj"]

        self.assertEqual(len(modules), 1)
        self.assertIs(modules[0], layer.self_attn.o_proj.linear)
        # The sigmoid gate multiplies the attention output; it does not write into
        # the residual stream, so it is not an ablation target.
        self.assertIsNot(modules[0], layer.self_attn.o_proj.gate_proj)

    def test_plain_o_proj_is_unchanged(self) -> None:
        model = _build_model(wrapped=False)
        layer = model.model.model.layers[0]

        self.assertIs(
            model.get_layer_modules(0)["attn.o_proj"][0], layer.self_attn.o_proj
        )

    def test_every_discovered_module_is_a_linear(self) -> None:
        # The invariant `apply_lora` relies on: PEFT only accepts leaf types, and
        # a single wrapped module in the target set aborts the run before trial 1.
        model = _build_model(wrapped=True)

        for layer_index in range(len(model.get_layers())):
            for component, modules in model.get_layer_modules(layer_index).items():
                self.assertTrue(modules, component)
                for module in modules:
                    self.assertIsInstance(module, nn.Linear, component)

    def test_discovered_modules_are_reachable_by_named_modules(self) -> None:
        # `apply_lora` maps the module back to a qualified name through
        # named_modules(); a module that is not in the tree silently drops out of
        # the target set.
        model = _build_model(wrapped=True)
        by_id = {id(module): name for name, module in model.model.named_modules()}

        for layer_index in range(len(model.get_layers())):
            for modules in model.get_layer_modules(layer_index).values():
                for module in modules:
                    self.assertIn(id(module), by_id)


if __name__ == "__main__":
    unittest.main()
