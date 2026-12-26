# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import tempfile
import unittest
from unittest.mock import patch

from heretic.system import drop_model_page_cache, trim_malloc


class DropModelPageCacheTests(unittest.TestCase):
    def test_evicts_safetensors_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "model.safetensors")
            index = os.path.join(tmp, "model.safetensors.index.json")
            readme = os.path.join(tmp, "README.md")
            for file_path, size in [
                (weights, 1024),
                (index, 64),
                (readme, 32),
            ]:
                with open(file_path, "wb") as f:
                    f.write(b"\0" * size)
            advised = []
            with patch(
                "os.posix_fadvise",
                side_effect=lambda fd, off, ln, flag: advised.append(flag) or 0,
            ):
                freed = drop_model_page_cache(tmp)
            self.assertEqual(freed, 1024 + 64)
            self.assertEqual(advised, [os.POSIX_FADV_DONTNEED] * 2)

    def test_nonexistent_dir_returns_zero(self) -> None:
        self.assertEqual(drop_model_page_cache("/nonexistent/path/xyz"), 0)

    def test_unresolvable_repo_id_returns_zero(self) -> None:
        # local_files_only snapshot_download for an unknown repo raises;
        # the helper must swallow it and return 0.
        self.assertEqual(drop_model_page_cache("no/such-repo-xyz"), 0)

    def test_io_error_during_advise_is_swallowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "model.safetensors")
            with open(weights, "wb") as f:
                f.write(b"\0" * 8)
            with patch("os.posix_fadvise", side_effect=OSError):
                freed = drop_model_page_cache(tmp)
            # Size was still counted, error swallowed.
            self.assertEqual(freed, 8)

    def test_repo_id_resolution_pins_revision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "model.safetensors")
            with open(weights, "wb") as f:
                f.write(b"\0" * 16)
            with patch(
                "huggingface_hub.snapshot_download",
                return_value=tmp,
            ) as download:
                freed = drop_model_page_cache(
                    "Qwen/Qwen4-35B-A3B",
                    revision="c06f0c19d9411aba77f8d5948f69ae825c7161cb",
                )
            download.assert_called_once_with(
                "Qwen/Qwen4-35B-A3B",
                local_files_only=True,
                revision="c06f0c19d9411aba77f8d5948f69ae825c7161cb",
            )
            self.assertEqual(freed, 16)

    def test_repo_id_resolution_without_revision_omits_kwarg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "model.safetensors")
            with open(weights, "wb") as f:
                f.write(b"\0" * 16)
            with patch(
                "huggingface_hub.snapshot_download",
                return_value=tmp,
            ) as download:
                drop_model_page_cache("Qwen/Qwen4-35B-A3B")
            download.assert_called_once_with(
                "Qwen/Qwen4-35B-A3B",
                local_files_only=True,
            )

    def test_trim_malloc_is_safe(self) -> None:
        # Must not raise with or without glibc available.
        trim_malloc()


class OffloadFolderTests(unittest.TestCase):
    def test_defaults_to_none(self) -> None:
        with patch("sys.argv", ["heretic"]):
            from heretic.config import Settings

            settings = Settings(model="dummy")
            self.assertIsNone(settings.offload_folder)

    def test_accepts_path(self) -> None:
        with patch("sys.argv", ["heretic"]):
            from heretic.config import Settings

            settings = Settings(model="dummy", offload_folder="/tmp/offload")
            self.assertEqual(settings.offload_folder, "/tmp/offload")

    def test_excluded_from_serialization(self) -> None:
        with patch("sys.argv", ["heretic"]):
            from heretic.config import Settings

            settings = Settings(model="dummy", offload_folder="/tmp/offload")
            serialized = settings.model_dump(mode="json")
            self.assertNotIn("offload_folder", serialized)


if __name__ == "__main__":
    unittest.main()
