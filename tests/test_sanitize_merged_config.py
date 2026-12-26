# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Tests for sanitize_merged_config: the merged model's saved config must
describe the dense exported weights, not inherit the source checkpoint's
quantization declaration, and must keep model_max_length."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from transformers import PretrainedConfig

from heretic.model import sanitize_merged_config


def _model_with(config: PretrainedConfig) -> SimpleNamespace:
    # sanitize_merged_config takes a model object and reaches into .config.
    return SimpleNamespace(config=config)


class _StubSourceConfig:
    """Stands in for AutoConfig.from_pretrained's return value."""

    def __init__(self, text_config=None, model_max_length=None):
        self.text_config = text_config
        self.model_max_length = model_max_length


class SanitizeMergedConfigTests(unittest.TestCase):
    def test_drops_stale_quantization_config(self) -> None:
        merged = PretrainedConfig()
        merged.quantization_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}

        with patch("heretic.model.AutoConfig") as auto_config:
            auto_config.from_pretrained.return_value = _StubSourceConfig()
            sanitize_merged_config(_model_with(merged), "/fake/source")

        self.assertIsNone(merged.quantization_config)

    def test_keeps_absent_quantization_config(self) -> None:
        merged = PretrainedConfig()
        # No quantization_config attribute at all.
        with patch("heretic.model.AutoConfig") as auto_config:
            auto_config.from_pretrained.return_value = _StubSourceConfig()
            sanitize_merged_config(_model_with(merged), "/fake/source")
        self.assertIsNone(getattr(merged, "quantization_config", None))

    def test_restores_model_max_length_from_text_config(self) -> None:
        merged = PretrainedConfig()
        merged.quantization_config = {"quant_method": "modelopt"}
        source = _StubSourceConfig(
            text_config=_StubSourceConfig(model_max_length=1048576)
        )
        with patch("heretic.model.AutoConfig") as auto_config:
            auto_config.from_pretrained.return_value = source
            sanitize_merged_config(_model_with(merged), "/fake/source")
        self.assertEqual(merged.model_max_length, 1048576)
        self.assertIsNone(merged.quantization_config)

    def test_does_not_override_existing_model_max_length(self) -> None:
        merged = PretrainedConfig()
        merged.model_max_length = 4096
        source = _StubSourceConfig(
            text_config=_StubSourceConfig(model_max_length=1048576)
        )
        with patch("heretic.model.AutoConfig") as auto_config:
            auto_config.from_pretrained.return_value = source
            sanitize_merged_config(_model_with(merged), "/fake/source")
        self.assertEqual(merged.model_max_length, 4096)

    def test_reads_top_level_when_no_text_config(self) -> None:
        merged = PretrainedConfig()
        source = _StubSourceConfig(model_max_length=8192)
        with patch("heretic.model.AutoConfig") as auto_config:
            auto_config.from_pretrained.return_value = source
            sanitize_merged_config(_model_with(merged), "/fake/source")
        self.assertEqual(merged.model_max_length, 8192)


if __name__ == "__main__":
    unittest.main()
