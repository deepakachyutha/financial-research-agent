"""Embedding back ends that all return 384-dimension unit vectors."""

import hashlib
import re
import threading
from functools import lru_cache
from typing import Protocol

import numpy as np

from ..config import EMBEDDING_DIM, get_settings


class Embedder(Protocol):
    name: str

    def documents(self, texts: list[str]) -> list[list[float]]: ...

    def query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    """bge-small running on the CPU through ONNX. Free, private and needs no key."""

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        settings = get_settings()
        self.name = settings.local_embedding_model
        self._model = TextEmbedding(self.name, cache_dir=str(settings.cache_dir / "models"))
        self._lock = threading.Lock()

    def documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return [v.tolist() for v in self._model.embed(texts, batch_size=32)]

    def query(self, text: str) -> list[float]:
        with self._lock:
            return next(iter(self._model.query_embed(text))).tolist()


class OpenAIEmbedder:
    def __init__(self) -> None:
        from langchain_openai import OpenAIEmbeddings

        settings = get_settings()
        if not settings.openai_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY")
        self.name = settings.openai_embedding_model
        self._model = OpenAIEmbeddings(model=self.name, dimensions=EMBEDDING_DIM, api_key=settings.openai_api_key)

    def documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.embed_documents(texts)

    def query(self, text: str) -> list[float]:
        return self._model.embed_query(text)


class HashEmbedder:
    """Deterministic bag-of-words vectors for tests. It matches words, not meaning."""

    name = "hash-384"

    def query(self, text: str) -> list[float]:
        vector = np.zeros(EMBEDDING_DIM)
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % EMBEDDING_DIM] += 1
        if not vector.any():
            vector[0] = 1.0
        return (vector / np.linalg.norm(vector)).tolist()

    def documents(self, texts: list[str]) -> list[list[float]]:
        return [self.query(t) for t in texts]


_load_lock = threading.Lock()


@lru_cache
def _build(provider: str) -> Embedder:
    return {"local": LocalEmbedder, "openai": OpenAIEmbedder, "hash": HashEmbedder}[provider]()


def get_embedder() -> Embedder:
    with _load_lock:  # lru_cache alone would let two threads load the model twice
        return _build(get_settings().embedding_provider)
