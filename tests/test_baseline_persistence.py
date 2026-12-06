# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from heretic.config import Settings as HereticSettings
from heretic.scorers.kl_divergence import KLDivergence, Settings as KLSettings
from heretic.scorers.raw_text_ll import RawTextLL, Settings as LLSettings


def _heretic_settings():
    # Constructed inside tests: BaseSettings' CLI source parses sys.argv,
    # which under pytest holds the runner's arguments.
    with patch("sys.argv", ["heretic"]):
        return HereticSettings(model="dummy")


def _mock_model(device="cpu"):
    model = MagicMock()
    param = MagicMock()
    param.device = torch.device(device)
    model.model.parameters.return_value = iter([param])
    return model


class KLBaselinePersistenceTests(unittest.TestCase):
    def _make_scorer(self, state_file):
        return KLDivergence(heretic_settings=_heretic_settings(), settings=KLSettings(baseline_state_file=state_file))

    def _ctx(self, logits):
        ctx = MagicMock()
        ctx.get_model.return_value = _mock_model()
        ctx.get_logits.return_value = logits
        return ctx

    def test_capture_persists_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = str(Path(tmp) / "kl-baseline.pt")
            scorer = self._make_scorer(state)
            logits = torch.randn(3, 7)
            ctx = self._ctx(logits)
            scorer.prompts = ["p1", "p2", "p3"]
            scorer.init(ctx)
            self.assertTrue(Path(state).is_file())
            saved = torch.load(state)
            self.assertEqual(saved.shape, (3, 7))
            # Capture path called get_logits exactly once.
            ctx.get_logits.assert_called_once()

    def test_load_skips_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = str(Path(tmp) / "kl-baseline.pt")
            scorer = self._make_scorer(state)
            scorer.prompts = ["p1"]
            ctx = self._ctx(torch.randn(1, 5))
            scorer.init(ctx)  # capture + persist
            ctx2 = self._ctx(torch.randn(1, 5))
            scorer.init(ctx2)  # second run: must load, not capture
            ctx2.get_logits.assert_not_called()
            self.assertEqual(scorer._baseline_logprobs.shape, (1, 5))

    def test_no_state_file_behaves_as_before(self) -> None:
        scorer = self._make_scorer(None)
        logits = torch.randn(2, 4)
        ctx = self._ctx(logits)
        scorer.prompts = ["p1", "p2"]
        scorer.init(ctx)
        ctx.get_logits.assert_called_once()


class LLBaselinePersistenceTests(unittest.TestCase):
    def _make_scorer(self, state_file):
        import tempfile

        tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        slice_path = Path(tmp) / "slice.jsonl"
        slice_path.write_text('{"text": "doc one"}\n{"text": "doc two"}\n')
        return RawTextLL(
            heretic_settings=_heretic_settings(),
            settings=LLSettings(slice_file=str(slice_path), baseline_state_file=state_file),
        ), tmp

    def test_capture_persists_state(self) -> None:
        scorer, tmp = self._make_scorer(None)
        state = str(Path(tmp) / "ll-baseline.pt")
        scorer.settings.baseline_state_file = state
        ctx = MagicMock()
        ctx.get_model.return_value = _mock_model()
        with patch(
            "heretic.scorers.raw_text_ll._doc_token_lls",
            return_value=torch.tensor([1.0, 2.0]),
        ) as doc_lls:
            scorer.init(ctx)
        doc_lls.assert_called_once()
        self.assertTrue(Path(state).is_file())
        self.assertEqual(torch.load(state).shape, (2,))

    def test_load_skips_capture(self) -> None:
        scorer, tmp = self._make_scorer(None)
        state = str(Path(tmp) / "ll-baseline.pt")
        scorer.settings.baseline_state_file = state
        ctx = MagicMock()
        ctx.get_model.return_value = _mock_model()
        with patch(
            "heretic.scorers.raw_text_ll._doc_token_lls",
            return_value=torch.tensor([1.0, 2.0]),
        ):
            scorer.init(ctx)
        scorer2, _ = self._make_scorer(state)
        scorer2.settings.slice_file = scorer.settings.slice_file
        ctx2 = MagicMock()
        ctx2.get_model.return_value = _mock_model()
        with patch(
            "heretic.scorers.raw_text_ll._doc_token_lls"
        ) as doc_lls2:
            scorer2.init(ctx2)
        doc_lls2.assert_not_called()
        self.assertEqual(scorer2._baseline_doc_lls.shape, (2,))


if __name__ == "__main__":
    unittest.main()
