"""
Vector store module using FAISS for efficient similarity search.

Manages embeddings, metadata, and nearest-neighbor queries.
"""

import os
import pickle
import numpy as np
import faiss
from typing import List, Tuple, Optional


class FAISSVectorStore:
    """FAISS-based vector store for research paper embeddings."""

    def __init__(self, embedding_dim: int = 768, index_path: str = "faiss_index"):
        """
        Initialize vector store.

        Args:
            embedding_dim: Dimension of embeddings
            index_path: Path to store FAISS index and metadata
        """
        self.embedding_dim = embedding_dim
        self.index_path = index_path
        self.index = faiss.IndexFlatL2(embedding_dim)  # L2 (Euclidean) distance
        self.metadata = []  # Store chunk metadata (chunk_id, paper_id, text, section)
        self.chunk_texts = {}  # chunk_id -> text mapping

        os.makedirs(index_path, exist_ok=True)

    def add_embeddings(
        self, embeddings: np.ndarray, metadatas: List[dict], texts: List[str]
    ) -> None:
        """
        Add embeddings and associated metadata to the store.

        Args:
            embeddings: 2D array of embeddings (n_embeddings, embedding_dim)
            metadatas: List of metadata dicts with chunk_id, paper_id, section
            texts: List of chunk texts
        """
        if len(embeddings) != len(metadatas) or len(embeddings) != len(texts):
            raise ValueError("Embeddings, metadatas, and texts must have same length")

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: got {embeddings.shape[1]}, "
                f"expected {self.embedding_dim}"
            )

        # Convert to float32 (required by FAISS)
        embeddings = embeddings.astype(np.float32)

        # Add to FAISS index
        self.index.add(embeddings)

        # Store metadata
        for metadata, text in zip(metadatas, texts):
            self.metadata.append(metadata)
            chunk_id = metadata.get("chunk_id", f"chunk_{len(self.metadata)}")
            self.chunk_texts[chunk_id] = text

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[dict, float, str]]:
        """
        Search for similar embeddings.

        Args:
            query_embedding: 1D embedding vector
            top_k: Number of results to return

        Returns:
            List of (metadata, distance, text) tuples, sorted by similarity
        """
        query_embedding = np.array([query_embedding], dtype=np.float32)

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.metadata):
                metadata = self.metadata[int(idx)]
                chunk_id = metadata.get("chunk_id")
                text = self.chunk_texts.get(chunk_id, "")

                # Convert L2 distance to similarity score (0-1)
                similarity = 1 / (1 + distance)

                results.append((metadata, similarity, text))

        return results

    def save(self) -> None:
        """Save index and metadata to disk."""
        # Save FAISS index
        faiss.write_index(self.index, os.path.join(self.index_path, "index.faiss"))

        # Save metadata
        with open(os.path.join(self.index_path, "metadata.pkl"), "wb") as f:
            pickle.dump(self.metadata, f)

        # Save chunk texts
        with open(os.path.join(self.index_path, "chunk_texts.pkl"), "wb") as f:
            pickle.dump(self.chunk_texts, f)

    def load(self) -> None:
        """Load index and metadata from disk."""
        try:
            # Load FAISS index
            self.index = faiss.read_index(os.path.join(self.index_path, "index.faiss"))

            # Load metadata
            with open(os.path.join(self.index_path, "metadata.pkl"), "rb") as f:
                self.metadata = pickle.load(f)

            # Load chunk texts
            with open(os.path.join(self.index_path, "chunk_texts.pkl"), "rb") as f:
                self.chunk_texts = pickle.load(f)
        except FileNotFoundError:
            pass  # Index doesn't exist yet

    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "unique_papers": len(set(m.get("paper_id") for m in self.metadata)),
        }
