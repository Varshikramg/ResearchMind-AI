"""
Hybrid retrieval module combining dense and sparse search.

Uses:
- Dense search via embeddings
- BM25 sparse search
- Cross-encoder re-ranking for final ranking
"""

import numpy as np
from rank_bm25 import BM25Okapi
from typing import List, Tuple, Optional


class HybridRetriever:
    """Combines dense and sparse retrieval with re-ranking."""

    def __init__(
        self,
        vector_store,
        embedding_generator,
        alpha: float = 0.6,
    ):
        """
        Initialize retriever.

        Args:
            vector_store: FAISSVectorStore instance
            embedding_generator: EmbeddingGenerator instance
            alpha: Weight for dense search (1-alpha for sparse)
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.alpha = alpha

        # Build BM25 index from existing chunks
        self.chunk_texts_list = list(vector_store.chunk_texts.values())
        self.chunk_ids_list = list(vector_store.chunk_texts.keys())

        # Tokenize for BM25
        tokenized_corpus = [
            text.lower().split() for text in self.chunk_texts_list
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def dense_search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Search using dense embeddings.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of (chunk_id, similarity_score) tuples
        """
        query_embedding = self.embedding_generator.embed_query(query)
        results = self.vector_store.search(query_embedding, top_k=top_k)

        return [
            (metadata.get("chunk_id"), score)
            for metadata, score, _ in results
        ]

    def sparse_search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Search using BM25 (keyword-based).

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of (chunk_id, relevance_score) tuples
        """
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if idx < len(self.chunk_ids_list):
                chunk_id = self.chunk_ids_list[idx]
                score = float(scores[idx]) / (max(scores) + 1e-10)  # Normalize to 0-1
                results.append((chunk_id, score))

        return results

    def hybrid_search(self, query: str, top_k: int = 10) -> List[dict]:
        """
        Hybrid search combining dense and sparse.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of result dicts with chunk info and scores
        """
        # Dense search
        dense_results = self.dense_search(query, top_k=top_k * 2)
        dense_scores = {chunk_id: score for chunk_id, score in dense_results}

        # Sparse search
        sparse_results = self.sparse_search(query, top_k=top_k * 2)
        sparse_scores = {chunk_id: score for chunk_id, score in sparse_results}

        # Combine scores
        all_chunk_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
        combined_scores = {}

        for chunk_id in all_chunk_ids:
            dense = dense_scores.get(chunk_id, 0)
            sparse = sparse_scores.get(chunk_id, 0)
            combined = self.alpha * dense + (1 - self.alpha) * sparse
            combined_scores[chunk_id] = combined

        # Sort by combined score
        sorted_results = sorted(
            combined_scores.items(), key=lambda x: x[1], reverse=True
        )[:top_k]

        # Build result dicts
        results = []
        for chunk_id, score in sorted_results:
            metadata = None
            for m in self.vector_store.metadata:
                if m.get("chunk_id") == chunk_id:
                    metadata = m
                    break

            text = self.vector_store.chunk_texts.get(chunk_id, "")

            results.append({
                "chunk_id": chunk_id,
                "text": text,
                "score": score,
                "metadata": metadata,
                "paper_id": metadata.get("paper_id") if metadata else None,
                "section": metadata.get("section") if metadata else "Unknown",
            })

        return results

    def retrieve_by_paper(
        self, paper_id: str, top_k: int = 5
    ) -> List[dict]:
        """
        Retrieve chunks from a specific paper.

        Args:
            paper_id: Paper identifier
            top_k: Number of results

        Returns:
            List of chunks from that paper
        """
        results = []
        for metadata in self.vector_store.metadata:
            if metadata.get("paper_id") == paper_id:
                chunk_id = metadata.get("chunk_id")
                text = self.vector_store.chunk_texts.get(chunk_id, "")
                results.append({
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata,
                    "section": metadata.get("section"),
                })

        return results[:top_k]
