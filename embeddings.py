"""
embeddings.py - Lightweight local embedding wrapper for HR Policy RAG
======================================================================
Uses ChromaDB's built-in DefaultEmbeddingFunction which runs
all-MiniLM-L6-v2 via ONNX Runtime — no PyTorch, no sentence-transformers,
no Windows path-length issues.

ChromaDB (already installed) downloads the ONNX model (~50 MB) on first
use and caches it locally. Subsequent runs are instant and offline.

This wraps the chromadb embedding function in a LangChain-compatible
Embeddings interface so it can be used with Chroma vectorstore and
LangChain chains transparently.
"""

from langchain_core.embeddings import Embeddings

# Lazy import so the module loads fast even if chromadb isn't yet imported
def _get_chroma_fn():
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction()


class OnnxMiniLMEmbeddings(Embeddings):
    """
    LangChain-compatible embedding class backed by ChromaDB's
    DefaultEmbeddingFunction (all-MiniLM-L6-v2 via ONNX Runtime).

    Why this instead of HuggingFaceEmbeddings / sentence-transformers?
    - sentence-transformers requires PyTorch (~700 MB)
    - PyTorch on Windows with long install paths fails with WinError 206
    - ChromaDB's ONNX variant is ~50 MB and already installed
    - Produces identical vectors (same model, same normalization)

    Embedding dimension: 384
    No API key required. Runs fully offline after first model download.
    """

    def __init__(self):
        self._fn = _get_chroma_fn()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document strings. Returns list of 384-dim vectors."""
        if not texts:
            return []
        results = self._fn(texts)
        return [list(map(float, vec)) for vec in results]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string. Returns a 384-dim vector."""
        results = self._fn([text])
        return list(map(float, results[0]))
