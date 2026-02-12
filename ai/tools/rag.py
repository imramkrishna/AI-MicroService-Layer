import logging
import numpy as np
from typing import List, Dict, Any
from pydantic import BaseModel
from lib.embeddings import generate_embedding
from .base import Tool

logger = logging.getLogger(__name__)

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a = np.array(vec1)
    b = np.array(vec2)
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

class RAGParameters(BaseModel):
    query: str
    chunks: List[Dict[str, Any]]
    top_k: int = 5
    min_similarity: float = 0.5

class RAGTool(Tool):
    def __init__(self, user_id: str):
        super().__init__(
            name="global_rag_search",
            description="Global RAG search across all user's documents using vector similarity.",
            parameters=RAGParameters
        )
        self.user_id = user_id

    async def execute(self, **kwargs) -> dict:
        """
        Global RAG search across all user's documents using vector similarity.

        Args:
            query: The search query to find relevant document chunks.
            chunks: List of document chunks with content and embedding vectors.
            top_k: Maximum number of results to return.
            min_similarity: Minimum similarity threshold (0-1).

        Returns:
            Dictionary containing search results with content, sources, and similarity scores.
        """
        query = kwargs["query"]
        chunks = kwargs["chunks",[]]
        top_k = kwargs["top_k",5]
        min_similarity = kwargs["min_similarity", 0.5]
        try:
            logger.info(f"Performing global RAG search for user {self.user_id} with query: {query}")

            # Generate embedding for the query
            query_emb = generate_embedding(query)

            # Compute similarities
            similarities = []
            for chunk in chunks:
                sim = cosine_similarity(query_emb, chunk['embedding'])
                if sim >= min_similarity:
                    similarities.append({
                        'content': chunk['content'],
                        'similarity': sim,
                        'metadata': chunk.get('metadata', {})
                    })

            # Sort by similarity descending and take top_k
            results = sorted(similarities, key=lambda x: x['similarity'], reverse=True)[:top_k]

            logger.info(f"Global RAG returned {len(results)} results")
            return {
                "success": True,
                "results": results,
                "query": query,
                "total_results": len(results)
            }

        except Exception as e:
            logger.error(f"Error in global RAG search: {str(e)}", exc_info=True)
            return {
                "success": False,
                "error": f"Failed to search documents: {str(e)}",
                "results": [],
                "query": query
            }


def ragtool(user_id: str):
    return RAGTool(user_id)