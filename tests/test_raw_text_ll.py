# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit tests for the raw-text loglikelihood scorer's math (stdlib unittest)."""

import json
import unittest

import torch

from heretic.scorers.raw_text_ll import _doc_token_lls


class _StubTokenizer:
    """Character-level tokenizer: each character is a token id (a-z -> 0-25)."""

    pad_token_id = 0
    eos_token_id = 26
    vocab_size = 27

    def __call__(self, text, return_tensors=None, return_token_type_ids=False):
        ids = torch.tensor(
            [[(ord(c) - ord("a")) % 27 for c in text.lower() if c.isalpha()]],
        )
        return {"input_ids": ids}


class _StubModel:
    """Uniform-distribution model: every token's LL is -log(vocab_size)."""

    def __init__(self, vocab_size=27):
        self._vocab_size = vocab_size
        self.device = torch.device("cpu")

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, input_ids):
        logits = torch.zeros(1, input_ids.shape[1], self._vocab_size)
        return type("Out", (), {"logits": logits})()


class DocTokenLLsTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = _StubTokenizer()
        self.model = _StubModel()
        self.cpu = torch.device("cpu")

    def test_uniform_model(self):
        lls = _doc_token_lls(["hello", "worldabcd"], self.model, self.tokenizer, self.cpu)
        expected = -torch.log(torch.tensor(27.0))
        self.assertTrue(torch.allclose(lls, expected.expand(2)))

    def test_mean_matches_manual(self):
        lls = _doc_token_lls(["abc"], self.model, self.tokenizer, self.cpu)
        self.assertEqual(lls.shape, (1,))
        # "abc": predicts b from a, c from b -> 2 tokens, uniform LL each.
        self.assertAlmostEqual(lls[0].item(), -3.295836866004329, places=6)

    def test_short_docs_are_skipped(self):
        # Single-character docs have < 2 tokens and are skipped.
        lls = _doc_token_lls(["a", "abcdef"], self.model, self.tokenizer, self.cpu)
        self.assertEqual(lls.shape, (1,))

    def test_empty_slice_raises(self):
        with self.assertRaises(ValueError):
            _doc_token_lls(["a", "b"], self.model, self.tokenizer, self.cpu)

    def test_slice_file_format(self):
        lines = [json.loads(line) for line in json.dumps({"text": "hello world"}).splitlines()]
        self.assertEqual(lines[0]["text"], "hello world")


if __name__ == "__main__":
    unittest.main()
