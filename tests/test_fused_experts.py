# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Offline tests for the two Inkling-2-Mini (``inkling2_loop``) blockers.

1. The MoE experts are three-dimensional parameters, not modules, so heretic's
   discovery sees nothing for ``mlp.down_proj`` and would silently ablate the
   attention only. ``fused_experts.py`` shims them.
2. The architecture re-runs its core layers, so a layer fires several times per
   forward and the module-I/O hook's "invoked at most once, in order" assumption
   does not hold. The capture must be last-pass-wins.

No download and no GPU: every model here is built in-process.
"""

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import Tensor, nn
from transformers import PreTrainedTokenizerFast

from heretic.fused_experts import (
    install_fused_expert_shims,
    is_fused_expert_block,
    remove_fused_expert_shims,
)
from heretic.model import Model
from heretic.utils import Prompt

VOCAB = {"<pad>": 0, "<unk>": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5}
CHAT_TEMPLATE = "{% for message in messages %}{{ message['content'] }} {% endfor %}"

HIDDEN = 4
INTERMEDIATE = 3
EXPERTS = 3
TOP_K = 2
PASSES = 3


def _make_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab=VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=CHAT_TEMPLATE,
    )
    tokenizer.padding_side = "left"
    return tokenizer


def _prompts() -> list[Prompt]:
    # Different lengths, so left-padding pads the shorter prompt while both end at
    # position -1 with distinct final tokens.
    return [
        Prompt(system="", user="alpha beta gamma"),
        Prompt(system="", user="delta"),
    ]


class _FusedExpertBlock(nn.Module):
    """Stand-in for ``Inkling2LoopExperts``: experts as fused 3-D parameters."""

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.num_experts = EXPERTS
        self.gate_up_proj = nn.Parameter(
            torch.randn(EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=generator)
        )
        self.down_proj = nn.Parameter(
            torch.randn(EXPERTS, HIDDEN, INTERMEDIATE, generator=generator)
        )
        self.gate = nn.Linear(HIDDEN, EXPERTS, bias=False)

    def _apply_gate(self, gate_up: Tensor) -> Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def forward(
        self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor
    ) -> Tensor:
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)

        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(
            2, 1, 0
        )
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert in expert_hit:
            expert_index = int(expert[0])
            if expert_index == self.num_experts:
                continue

            top_k_pos, token_index = torch.where(expert_mask[expert_index])

            current_hidden_states = self._apply_gate(
                F.linear(hidden_states[token_index], self.gate_up_proj[expert_index])
            )
            current_hidden_states = F.linear(
                current_hidden_states, self.down_proj[expert_index]
            )
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_index, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_index, current_hidden_states.to(final_hidden_states.dtype)
            )

        return final_hidden_states.to(hidden_states.dtype)


class _MoELayer(nn.Module):
    """Stand-in for ``Inkling2LoopSlidingDecoderLayer`` (the parts heretic touches)."""

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = _FusedExpertBlock(generator)
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        # Attention first, so an `attn.o_proj` hook sees the layer input.
        hidden_states = cast(nn.Linear, self.self_attn.o_proj)(hidden_states)

        # The real block flattens the token grid before routing, exactly like this.
        batch_size, sequence_length, hidden_size = hidden_states.shape
        flattened = hidden_states.view(-1, hidden_size)

        experts = cast(_FusedExpertBlock, self.mlp.experts)
        routing_weights = experts.gate(flattened)
        top_k_weights, top_k_index = routing_weights.topk(TOP_K, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        output = experts(flattened, top_k_index, top_k_weights)
        return hidden_states + output.view(batch_size, sequence_length, hidden_size)


class _LoopedModel(nn.Module):
    """Stand-in for the looped architecture: the core layers run PASSES times."""

    def __init__(self, embeddings: Tensor, generator: torch.Generator) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.embeddings = embeddings
        language_model = nn.Module()
        language_model.layers = nn.ModuleList([_MoELayer(generator) for _ in range(2)])
        inner: Any = nn.Module()
        inner.language_model = language_model
        self.model = inner
        self.passes = PASSES

    def forward(self, input_ids: Tensor) -> Tensor:
        hidden_states = self.embeddings[input_ids]
        for _ in range(self.passes):
            for layer in cast(nn.ModuleList, self.model.language_model.layers):
                hidden_states = cast(_MoELayer, layer)(hidden_states)
        return hidden_states

    def generate(self, input_ids: Tensor, **kwargs: Any) -> Tensor:
        self.forward(input_ids)
        return input_ids


def _build_model(generator: torch.Generator) -> Model:
    embeddings = torch.randn(len(VOCAB), HIDDEN, generator=generator)
    model = Model.__new__(Model)
    model.model = cast(Any, _LoopedModel(embeddings, generator))
    model.tokenizer = _make_tokenizer()
    model.supports_system_role = True
    model.settings = cast(Any, SimpleNamespace(response_prefix="", batch_size=2))
    return model


class _QwenStyleFusedExpertBlock(nn.Module):
    """Stand-in for ``Qwen4MoeTextExperts``: same fused layout, inline gate.

    Qwen4 MoE has no ``_apply_gate`` helper — its forward chunks the fused
    ``gate_up_proj`` output and applies ``act_fn(gate) * up`` directly. The shim
    must recognize and reproduce this convention (gap map GAP-1).
    """

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.num_experts = EXPERTS
        self.gate_up_proj = nn.Parameter(
            torch.randn(EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=generator)
        )
        self.down_proj = nn.Parameter(
            torch.randn(EXPERTS, HIDDEN, INTERMEDIATE, generator=generator)
        )
        self.gate = nn.Linear(HIDDEN, EXPERTS, bias=False)
        self.act_fn = nn.SiLU()

    def forward(
        self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor
    ) -> Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)

        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(
            2, 1, 0
        )
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert in expert_hit:
            expert_index = int(expert[0])
            if expert_index == self.num_experts:
                continue

            top_k_pos, token_index = torch.where(expert_mask[expert_index])

            current_state = hidden_states[token_index]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_index]).chunk(
                2, dim=-1
            )
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(
                current_hidden_states, self.down_proj[expert_index]
            )
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_index, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_index, current_hidden_states.to(final_hidden_states.dtype)
            )

        return final_hidden_states.to(hidden_states.dtype)


class _QwenStyleMoELayer(nn.Module):
    """Stand-in Qwen4-style layer: experts without a gate helper."""

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = _QwenStyleFusedExpertBlock(generator)
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = cast(nn.Linear, self.self_attn.o_proj)(hidden_states)

        batch_size, sequence_length, hidden_size = hidden_states.shape
        flattened = hidden_states.view(-1, hidden_size)

        experts = cast(_QwenStyleFusedExpertBlock, self.mlp.experts)
        routing_weights = experts.gate(flattened)
        top_k_weights, top_k_index = routing_weights.topk(TOP_K, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        output = experts(flattened, top_k_index, top_k_weights)
        return hidden_states + output.view(batch_size, sequence_length, hidden_size)


class _QwenStyleModel(nn.Module):
    """Minimal Qwen4-shaped model for the act_fn-gate shim tests."""

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        language_model = nn.Module()
        language_model.layers = nn.ModuleList(
            [_QwenStyleMoELayer(generator) for _ in range(2)]
        )
        inner: Any = nn.Module()
        inner.language_model = language_model
        self.model = inner


class _LooseFusedExpertBlock(nn.Module):
    """3-D fused parameters with NEITHER gate convention — must stay unshimmed."""

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.num_experts = EXPERTS
        self.gate_up_proj = nn.Parameter(
            torch.randn(EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=generator)
        )
        self.down_proj = nn.Parameter(
            torch.randn(EXPERTS, HIDDEN, INTERMEDIATE, generator=generator)
        )


class FusedExpertTests(unittest.TestCase):
    def setUp(self) -> None:
        self.generator = torch.Generator().manual_seed(1234)

    def test_install_exposes_every_expert_as_a_modifiable_module(self) -> None:
        model = _build_model(self.generator)

        # Without shims the MoE is invisible: `mlp.down_proj` does not exist at all
        # (the experts live in two fused 3-D parameters on the block below it), so
        # discovery silently finds the attention only.
        self.assertNotIn("mlp.down_proj", model.get_layer_modules(0))
        self.assertIn("attn.o_proj", model.get_layer_modules(0))

        self.assertEqual(install_fused_expert_shims(model.model), 2)

        modules = model.get_layer_modules(0)["mlp.down_proj"]
        self.assertEqual(len(modules), EXPERTS)
        for shim_down_proj in modules:
            self.assertEqual(shim_down_proj.weight.shape, (HIDDEN, INTERMEDIATE))

    def test_shim_weights_alias_the_fused_parameters(self) -> None:
        model = _build_model(self.generator)
        experts = model.model.model.language_model.layers[0].mlp.experts
        install_fused_expert_shims(model.model)

        for index, shim in enumerate(experts.expert_shims):
            # Same storage, so a LoRA merge into the shim lands in the checkpoint
            # layout and nothing has to be copied back.
            self.assertEqual(
                shim.down_proj.weight.data_ptr(),
                experts.down_proj.data_ptr()
                + index
                * experts.down_proj[0].numel()
                * experts.down_proj.element_size(),
            )
            self.assertEqual(
                shim.gate_up_proj.data_ptr(), experts.gate_up_proj[index].data_ptr()
            )

    def test_merge_through_the_shim_writes_into_the_fused_parameter(self) -> None:
        model = _build_model(self.generator)
        experts = model.model.model.language_model.layers[0].mlp.experts
        install_fused_expert_shims(model.model)

        before = experts.down_proj.detach().clone()
        shim = experts.expert_shims[1]

        # This is exactly what PEFT's merge does to a wrapped module's weight.
        shim.down_proj.weight.data += 1.0

        self.assertTrue(torch.equal(experts.down_proj[1], before[1] + 1.0))
        self.assertTrue(torch.equal(experts.down_proj[0], before[0]))

    def test_shimmed_forward_reproduces_the_original_block(self) -> None:
        model = _build_model(self.generator)
        layer = model.model.model.language_model.layers[0]
        experts = layer.mlp.experts

        hidden_states = torch.randn(4, HIDDEN, generator=self.generator)
        weights = experts.gate(hidden_states)
        top_k_weights, top_k_index = weights.topk(TOP_K, dim=-1)

        expected = experts(hidden_states, top_k_index, top_k_weights)
        install_fused_expert_shims(model.model)
        self.assertTrue(
            torch.allclose(
                experts(hidden_states, top_k_index, top_k_weights),
                expected,
                atol=1e-6,
            )
        )

    def test_removal_restores_the_original_forward(self) -> None:
        model = _build_model(self.generator)
        experts = model.model.model.language_model.layers[0].mlp.experts
        original_forward = experts.forward

        install_fused_expert_shims(model.model)
        self.assertIsNot(experts.forward, original_forward)

        self.assertEqual(remove_fused_expert_shims(model.model), 2)
        self.assertFalse(hasattr(experts, "expert_shims"))
        self.assertEqual(experts.forward, original_forward)

        # Idempotent, and a second install after removal still works.
        self.assertEqual(remove_fused_expert_shims(model.model), 0)
        self.assertEqual(install_fused_expert_shims(model.model), 2)

    def test_install_is_idempotent(self) -> None:
        model = _build_model(self.generator)
        self.assertEqual(install_fused_expert_shims(model.model), 2)
        self.assertEqual(install_fused_expert_shims(model.model), 0)

    def test_is_fused_expert_block_rejects_other_modules(self) -> None:
        self.assertTrue(is_fused_expert_block(_FusedExpertBlock(self.generator)))
        self.assertFalse(is_fused_expert_block(nn.Linear(HIDDEN, HIDDEN)))
        # A module that merely has 3-D parameters but no routing helper is left alone.
        loose = nn.Module()
        loose.num_experts = EXPERTS  # ty: ignore[invalid-assignment]
        loose.gate_up_proj = nn.Parameter(torch.zeros(EXPERTS, 2, HIDDEN))
        loose.down_proj = nn.Parameter(torch.zeros(EXPERTS, HIDDEN, 2))
        self.assertFalse(is_fused_expert_block(loose))

    def test_qwen4_style_block_without_gate_helper_is_accepted(self) -> None:
        # Qwen4 MoE gates inline via act_fn; no _apply_gate exists.
        block = _QwenStyleFusedExpertBlock(self.generator)
        self.assertFalse(hasattr(block, "_apply_gate"))
        self.assertTrue(is_fused_expert_block(block))

    def test_qwen4_style_block_with_wrong_gate_up_layout_is_rejected(self) -> None:
        # The chunk-2 gate-up convention requires gate_up_proj to hold
        # 2 x intermediate per expert; anything else stays untouched.
        block = _QwenStyleFusedExpertBlock(self.generator)
        block.gate_up_proj = nn.Parameter(
            torch.randn(EXPERTS, INTERMEDIATE, HIDDEN, generator=self.generator)
        )
        self.assertFalse(is_fused_expert_block(block))

    def test_qwen4_style_shim_reproduces_the_original_block(self) -> None:
        model = _QwenStyleModel(self.generator)
        experts = model.model.language_model.layers[0].mlp.experts

        hidden_states = torch.randn(4, HIDDEN, generator=self.generator)
        weights = experts.gate(hidden_states)
        top_k_weights, top_k_index = weights.topk(TOP_K, dim=-1)

        expected = experts(hidden_states, top_k_index, top_k_weights)
        installed = install_fused_expert_shims(model)
        self.assertEqual(installed, 2)

        # The original accumulates in the input dtype; the shim in float32, so
        # compare with a tolerance that absorbs the accumulation order only.
        self.assertTrue(
            torch.allclose(
                experts(hidden_states, top_k_index, top_k_weights),
                expected,
                atol=1e-5,
                rtol=1e-4,
            )
        )

    def test_qwen4_style_shim_weights_alias_the_fused_parameters(self) -> None:
        model = _QwenStyleModel(self.generator)
        experts = model.model.language_model.layers[0].mlp.experts
        install_fused_expert_shims(model)

        before = experts.down_proj.detach().clone()
        shim = experts.expert_shims[1]
        shim.down_proj.weight.data += 1.0

        # LoRA merges through the shim must land in the checkpoint layout.
        self.assertTrue(torch.equal(experts.down_proj[1], before[1] + 1.0))
        self.assertTrue(torch.equal(experts.down_proj[0], before[0]))

    def test_qwen4_style_discovery_exposes_experts_after_install(self) -> None:
        model = _build_model(self.generator)
        # Swap one layer's Inkling-style block for the Qwen4-style one: discovery
        # must still find EXPERTS down projections through the same container path.
        model.model.model.language_model.layers[1].mlp.experts = (
            _QwenStyleFusedExpertBlock(self.generator)
        )
        self.assertNotIn("mlp.down_proj", model.get_layer_modules(1))

        installed = install_fused_expert_shims(model.model)
        self.assertEqual(installed, 2)

        modules = model.get_layer_modules(1)["mlp.down_proj"]
        self.assertEqual(len(modules), EXPERTS)

    def test_gateless_fused_block_is_left_alone(self) -> None:
        # Fused layout but no gate convention at all: never shimmed.
        block = _LooseFusedExpertBlock(self.generator)
        self.assertFalse(is_fused_expert_block(block))
        self.assertEqual(install_fused_expert_shims(block), 0)
        self.assertFalse(hasattr(block, "expert_shims"))


class LoopedLayerCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.generator = torch.Generator().manual_seed(4321)

    def test_looped_layers_capture_the_last_pass(self) -> None:
        model = _build_model(self.generator)
        install_fused_expert_shims(model.model)
        inner = cast(Any, model.model)
        layers = inner.model.language_model.layers

        inputs = model._tokenize_prompts(_prompts())
        input_ids = cast(Tensor, inputs["input_ids"])

        # Count the invocations to prove the loop really re-runs the layers...
        invocations: list[int] = []
        handles = [
            layer.register_forward_hook(lambda *_: invocations.append(1))
            for layer in layers
        ]
        inner.generate(input_ids=input_ids)
        for handle in handles:
            handle.remove()

        self.assertEqual(len(invocations), 2 * PASSES)

        # ...then replay the loop to obtain the activations of the LAST pass, which
        # is what the capture must return: the modification applies on every pass,
        # and only the last one feeds the rest of the network.
        hidden_states = inner.embeddings[input_ids]
        for _ in range(PASSES - 1):
            for layer in layers:
                hidden_states = cast(_MoELayer, layer)(hidden_states)

        # Record each layer's input on the final pass, then advance.
        expected_inputs: list[Tensor] = []
        for layer in layers:
            expected_inputs.append(hidden_states[:, -1, :].clone())
            hidden_states = cast(_MoELayer, layer)(hidden_states)

        module_io = model.get_module_io(_prompts())

        for layer_index, layer in enumerate(layers):
            captured = module_io[layer_index]["attn.o_proj"][0]
            expected_input = expected_inputs[layer_index]
            expected_output = cast(nn.Linear, layer.self_attn.o_proj)(expected_input)
            self.assertTrue(torch.allclose(captured[0], expected_input, atol=1e-5))
            self.assertTrue(torch.allclose(captured[1], expected_output, atol=1e-5))

    def test_routed_experts_capture_gathered_rows_without_raising(self) -> None:
        # A routed expert is called with only the tokens routed to it, so its
        # activations are 2-D with an expert-specific row count - not the token
        # grid, and not batch_size * sequence_length.
        model = _build_model(self.generator)
        install_fused_expert_shims(model.model)

        module_io = model.get_module_io(_prompts())

        captured = 0
        for layer_io in module_io:
            for module_index, (captured_input, captured_output) in layer_io[
                "mlp.down_proj"
            ].items():
                self.assertEqual(captured_input.shape[0], captured_output.shape[0])
                self.assertEqual(captured_input.shape[1], INTERMEDIATE)
                self.assertEqual(captured_output.shape[1], HIDDEN)
                self.assertNotEqual(
                    captured_input.shape[0], len(_prompts()) * 3, module_index
                )
                captured += 1

        self.assertGreater(captured, 0)


if __name__ == "__main__":
    unittest.main()
