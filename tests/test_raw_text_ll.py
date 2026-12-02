# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit tests for the raw-text loglikelihood scorer's math."""

import json

import pytest
import torch

from heretic.scorers.raw_text_ll import _doc_token_lls


class _StubTokenizer:
    """Character-level tokenizer: each character is a token id (a-z -> 0-25)."""

    pad_token_id = 0
    eos_token_id = 26

    def __init__(self):
        self.vocab_size = 27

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


def _write_slice(tmp_path, texts):
    path = tmp_path / "slice.jsonl"
    path.write_text("\n".join(json.dumps({"text": t}) for t in texts))
    return str(path)


def test_doc_token_lls_uniform_model(tmp_path):
    tokenizer = _StubTokenizer()
    model = _StubModel()
    texts = ["hello", "worldabcd"]
    lls = _doc_token_lls(texts, model, tokenizer, torch.device("cpu"))
    expected = -torch.log(torch.tensor(27.0))
    assert torch.allclose(lls, expected.expand(2))


def test_doc_token_lls_mean_matches_manual(tmp_path):
    tokenizer = _StubTokenizer()
    model = _StubModel()
    lls = _doc_token_lls(["abc"], model, tokenizer, torch.device("cpu"))
    assert lls.shape == (1,)
    # "abc": predicts b from a, c from b -> 2 tokens, uniform LL each.
    assert abs(lls[0].item() - (-3.295836866004329)) < 1e-6


def test_short_docs_are_skipped(tmp_path):
    tokenizer = _StubTokenizer()
    model = _StubModel()
    # Single-character docs have < 2 tokens and are skipped.
    lls = _doc_token_lls(["a", "abcdef"], model, tokenizer, torch.device("cpu"))
    assert lls.shape == (1,)


def test_empty_slice_raises(tmp_path):
    tokenizer = _StubTokenizer()
    model = _StubModel()
    with pytest.raises(ValueError):
        _doc_token_lls(["a", "b"], model, tokenizer, torch.device("cpu"))


def test_slice_file_format(tmp_path):
    path = _write_slice(tmp_path, ["hello world"])
    lines = [json.loads(line) for line in open(path)]
    assert lines[0]["text"] == "hello world"
