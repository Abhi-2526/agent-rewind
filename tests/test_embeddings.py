"""The embeddings extra, tested against a fake sentence-transformers ($0)."""

from __future__ import annotations

import sys
import types

import pytest

import rewind
from rewind.similarity import get_similarity, lexical_similarity, set_similarity


@pytest.fixture(autouse=True)
def restore_similarity():
    before = get_similarity()
    yield
    set_similarity(before)


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    """Deterministic 'embeddings': bag-of-words counts over a tiny vocab."""
    mod = types.ModuleType("sentence_transformers")
    vocab = ["weather", "sf", "flight", "please"]

    class SentenceTransformer:
        def __init__(self, model_name):
            self.model_name = model_name

        def encode(self, text):
            t = text.lower()
            return [float(t.count(w)) for w in vocab]

    mod.SentenceTransformer = SentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    return mod


def test_missing_extra_raises_with_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match=r"agent-rewind\[embeddings\]"):
        rewind.use_embedding_similarity()


def test_semantic_backend_matches_paraphrases(fake_sentence_transformers):
    scorer = rewind.use_embedding_similarity()
    assert get_similarity() is scorer, "must install itself as the active backend"

    # Same meaning, different words around the shared content words.
    a = "what's the weather in SF"
    b = "SF weather please please please"
    assert scorer(a, a) == pytest.approx(1.0)
    assert scorer(a, b) > lexical_similarity(a, b), (
        "the point of the extra: paraphrases score higher semantically"
    )
    assert scorer("weather sf", "flight") == 0.0, "disjoint meanings score 0"


def test_identical_requests_score_one(fake_sentence_transformers):
    scorer = rewind.use_embedding_similarity()
    req = {"prompt": "weather in sf", "model": "m"}
    assert scorer(req, dict(req)) == pytest.approx(1.0)
