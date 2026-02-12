import logging
import numpy as np
from typing import List, Optional, Dict, Any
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

class LocalRAGParameters(BaseModel):
    query: str
    top_k: int = 5
    min_similarity: float = 0.4

class LocalRAGTool(Tool):
    def __init__(self, chunks: Optional[List[Dict[str, Any]]] = None, project_ids: Optional[List[str]] = None, file_ids: Optional[List[str]] = None, user_id: Optional[str] = None):
        super().__init__(
            name="local_rag_search",
            description="Local RAG search within provided chunks using vector similarity.",
            parameters=LocalRAGParameters
        )
        self.chunks = chunks or []
        self.project_ids = project_ids
        self.file_ids = file_ids
        self.user_id = user_id

    def execute(self, **kwargs) -> dict:
        """
        Local RAG search within provided chunks using vector similarity.

        Args:
            query: The search query to find relevant document chunks.
            top_k: Maximum number of results to return.
            min_similarity: Minimum similarity threshold (0-1).

        Returns:
            Dictionary containing search results with content, sources, and similarity scores.
        """
        query = kwargs["query"]
        chunks = self.chunks
        top_k = kwargs["top_k"]
        min_similarity = kwargs["min_similarity"]
        try:
            logger.info(f"Performing local RAG search for user {self.user_id} with query: {query}")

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

            logger.info(f"Local RAG returned {len(results)} results")
            return {
                "success": True,
                "results": results,
                "query": query,
                "total_results": len(results)
            }

        except Exception as e:
            logger.error(f"Error in local RAG search: {str(e)}", exc_info=True)
            return {
                "success": False,
                "error": f"Failed to search documents: {str(e)}",
                "results": [],
                "query": query
            }


def create_local_rag_tool(chunks: Optional[List[Dict[str, Any]]] = None, project_ids: Optional[List[str]] = None, file_ids: Optional[List[str]] = None, user_id: Optional[str] = None):
    return LocalRAGTool(chunks, project_ids, file_ids, user_id)