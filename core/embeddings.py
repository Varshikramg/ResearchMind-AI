"""
Embeddings module for generating dense vector representations of text.

Uses BGE embeddings (trained on academic papers) which are ideal for
research paper understanding.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List


class EmbeddingGenerator:
    """Generate embeddings for research paper chunks."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        """
        Initialize embedding model.

        Args:
            model_name: HuggingFace model identifier
                Options: "BAAI/bge-base-en-v1.5" (best), "sentence-transformers/all-MiniLM-L6-v2" (fast)
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single piece of text.

        Args:
            text: Input text to embed

        Returns:
            1D numpy array of embeddings
        """
        if not text or not text.strip():
            return np.zeros(self.embedding_dim)

        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32)

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed multiple texts efficiently.

        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing

        Returns:
            2D numpy array (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)

        embeddings = self.model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a search query (can use special formatting).

        Args:
            query: User's research question

        Returns:
            1D numpy array of embeddings
        """
        return self.embed_text(query)

    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Similarity score (0-1)
        """
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(embedding1, embedding2) / (norm1 * norm2))
