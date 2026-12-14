"""InfiniteContext.retrieve() must return the stored messages that match the question.

These tests need the compiled bindings (``maturin develop``) but no embedding model and
no Ollama server: the vectors are written by hand, and nothing calls ``chat()``.

Run with: ``python -m pytest tests/test_retrieve.py``
"""

import pytest

import infinite_context
from infinite_context import _core
from infinite_context import context as context_module

DIMS = 8
UNUSED_HOST = "http://127.0.0.1:9"  # never contacted: no test calls chat() or generate()


def one_hot(i):
    vector = [0.0] * DIMS
    vector[i] = 1.0
    return vector


def filled_core():
    """A Rust InfiniteContext holding 'message 0' .. 'message 7', each on its own axis."""
    ctx = _core.InfiniteContext("unused-model", DIMS, UNUSED_HOST)
    for i in range(DIMS):
        ctx.add(one_hot(i), f"message {i}")
    return ctx


@pytest.mark.parametrize("target", [0, 3, DIMS - 1])
def test_core_retrieve_returns_the_matching_message(target):
    results = filled_core().retrieve(one_hot(target), 1)
    assert [text for text, _ in results] == [f"message {target}"]


def test_core_retrieve_top_k_contains_the_match_first():
    results = filled_core().retrieve(one_hot(5), 3)
    assert results[0][0] == "message 5"
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)
    assert len(results) == 3


def test_core_retrieve_after_save_and_load(tmp_path):
    path = str(tmp_path / "memory.hat")
    filled_core().save(path)
    loaded = _core.InfiniteContext.load(path, "unused-model", UNUSED_HOST)
    assert [t for t, _ in loaded.retrieve(one_hot(6), 1)] == ["message 6"]


class AxisEmbedder:
    """Stands in for SentenceTransformer: each known sentence gets its own axis."""

    sentences = [
        "My name is Alex.",
        "The experiment showed a 47% improvement.",
        "For lunch I had a burrito.",
        "The pods were OOMKilled.",
    ]

    def __init__(self, name):
        self.name = name

    def get_sentence_embedding_dimension(self):
        return DIMS

    def encode(self, text, normalize_embeddings=True):
        import numpy as np

        vector = np.zeros(DIMS, dtype=np.float32)
        for i, sentence in enumerate(self.sentences):
            if sentence.split()[1] in text:
                vector[i] = 1.0
        if not vector.any():
            vector[-1] = 1.0
        return vector


def test_python_wrapper_retrieve_returns_the_matching_message(monkeypatch):
    monkeypatch.setattr(context_module, "HAS_SENTENCE_TRANSFORMERS", True)
    monkeypatch.setattr(context_module, "SentenceTransformer", AxisEmbedder, raising=False)

    ctx = infinite_context.InfiniteContext(model="unused-model", ollama_host=UNUSED_HOST)
    for sentence in AxisEmbedder.sentences:
        ctx.add(sentence)

    results = ctx.retrieve("Why were the pods OOMKilled?", k=1)
    assert [text for text, _ in results] == ["The pods were OOMKilled."]
