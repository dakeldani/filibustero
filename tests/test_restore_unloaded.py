# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Tests for restore_unloaded_tensors: checkpoint tensors that from_pretrained
deliberately skips (e.g. Qwen4's MTP head via _keys_to_ignore_on_load_unexpected)
must reappear in a merged export, byte-identical from the source checkpoint.

No download and no GPU: real safetensors files, built in temporary directories.
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from heretic.model import restore_unloaded_tensors


def _write_shard(directory: str, name: str, tensors: dict[str, torch.Tensor]) -> None:
    save_file(tensors, os.path.join(directory, name), metadata={"format": "pt"})


def _write_index(
    directory: str,
    weight_map: dict[str, str],
    total_size: int,
) -> None:
    with open(
        os.path.join(directory, "model.safetensors.index.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            file,
            indent=2,
        )


class RestoreUnloadedTensorsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = self._tmp.name

        self.source = os.path.join(base, "source")
        self.export = os.path.join(base, "export")
        os.mkdir(self.source)
        os.mkdir(self.export)

        torch.manual_seed(7)
        # "model." keys: loaded and re-exported by save_pretrained. "mtp." keys:
        # dropped at load (the Qwen4 MTP-head pattern), present only in the source.
        self.model_tensors = {
            "model.layers.0.attn.o_proj.weight": torch.randn(2, 2),
        }
        self.mtp_tensors = {
            "mtp.fc.weight": torch.randn(2, 2),
            "mtp.eh_proj.weight": torch.randn(2, 2),
        }

        _write_shard(self.source, "model-00001-of-00002.safetensors", self.model_tensors)
        _write_shard(self.source, "model-00002-of-00002.safetensors", self.mtp_tensors)
        total = sum(t.numel() * t.element_size() for t in self.model_tensors.values())
        total += sum(t.numel() * t.element_size() for t in self.mtp_tensors.values())
        _write_index(
            self.source,
            {
                "model.layers.0.attn.o_proj.weight": "model-00001-of-00002.safetensors",
                "mtp.fc.weight": "model-00002-of-00002.safetensors",
                "mtp.eh_proj.weight": "model-00002-of-00002.safetensors",
            },
            total,
        )

        # The export: same model keys, no MTP tensors — what save_pretrained writes
        # when the head was never loaded.
        _write_shard(self.export, "model-00001-of-00001.safetensors", self.model_tensors)
        export_total = sum(
            t.numel() * t.element_size() for t in self.model_tensors.values()
        )
        _write_index(
            self.export,
            {"model.layers.0.attn.o_proj.weight": "model-00001-of-00001.safetensors"},
            export_total,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_restores_missing_tensors_byte_identical(self) -> None:
        restored = restore_unloaded_tensors(self.source, self.export)

        self.assertEqual(sorted(restored), ["mtp.eh_proj.weight", "mtp.fc.weight"])

        from safetensors.torch import load_file

        shard = os.path.join(
            self.export, "model-00002-of-00002.safetensors"
        )
        self.assertTrue(os.path.isfile(shard))
        tensors = load_file(shard)
        self.assertEqual(set(tensors), {"mtp.fc.weight", "mtp.eh_proj.weight"})
        for name, tensor in self.mtp_tensors.items():
            self.assertTrue(torch.equal(tensors[name], tensor))

    def test_accepts_a_hub_repo_id_resolved_from_cache(self) -> None:
        # settings.model holds a repo id ("Qwen/Qwen4-35B-A3B"), not a path; the
        # resolver must map it to the local hub cache (no network) before reading
        # the source index.
        with mock.patch(
            "huggingface_hub.snapshot_download",
            return_value=self.source,
        ) as snapshot_download:
            restored = restore_unloaded_tensors("Qwen/Fake-Model", self.export)

        self.assertEqual(sorted(restored), ["mtp.eh_proj.weight", "mtp.fc.weight"])
        snapshot_download.assert_called_once_with(
            "Qwen/Fake-Model", local_files_only=True
        )

    def test_updates_the_index(self) -> None:
        restore_unloaded_tensors(self.source, self.export)

        with open(
            os.path.join(self.export, "model.safetensors.index.json"), encoding="utf-8"
        ) as file:
            index = json.load(file)

        weight_map = index["weight_map"]
        self.assertEqual(
            weight_map["model.layers.0.attn.o_proj.weight"],
            "model-00001-of-00001.safetensors",
        )
        self.assertEqual(weight_map["mtp.fc.weight"], "model-00002-of-00002.safetensors")
        self.assertEqual(
            weight_map["mtp.eh_proj.weight"], "model-00002-of-00002.safetensors"
        )

        expected_total = sum(
            t.numel() * t.element_size()
            for t in [*self.model_tensors.values(), *self.mtp_tensors.values()]
        )
        self.assertEqual(index["metadata"]["total_size"], expected_total)

    def test_idempotent_when_nothing_is_missing(self) -> None:
        first = restore_unloaded_tensors(self.source, self.export)
        self.assertEqual(sorted(first), ["mtp.eh_proj.weight", "mtp.fc.weight"])
        self.assertEqual(restore_unloaded_tensors(self.source, self.export), [])

        from safetensors.torch import load_file

        # A second call must not add another shard.
        shards = [f for f in os.listdir(self.export) if f.endswith(".safetensors")]
        self.assertEqual(len(shards), 2)

        tensors = load_file(
            os.path.join(self.export, "model-00002-of-00002.safetensors")
        )
        self.assertEqual(set(tensors), {"mtp.fc.weight", "mtp.eh_proj.weight"})

    def test_raises_when_the_export_has_no_index(self) -> None:
        empty = os.path.join(self._tmp.name, "empty")
        os.mkdir(empty)
        with self.assertRaises(ValueError):
            restore_unloaded_tensors(self.source, empty)

    def test_raises_when_the_source_has_no_index(self) -> None:
        bare = os.path.join(self._tmp.name, "bare")
        os.mkdir(bare)
        with self.assertRaises(ValueError):
            restore_unloaded_tensors(bare, self.export)


if __name__ == "__main__":
    unittest.main()
