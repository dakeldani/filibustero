# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import tempfile
import unittest
from unittest.mock import patch

from heretic.system import drop_model_page_cache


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


if __name__ == "__main__":
    unittest.main()
