from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import numpy as np
from lib.error_utils import ValidationError, ProcessingError, create_error_response, create_success_response
from lib.embeddings import generate_embedding
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

class ChunkData(BaseModel):
    content: str
    embedding: List[float]
    metadata: Optional[Dict[str, Any]] = {}

class RAGSearchRequest(BaseModel):
    query: str
    chunks: List[ChunkData]
    top_k: int = 5
    min_similarity: float = 0.4

class RAGSearchResult(BaseModel):
    content: str
    similarity: float
    metadata: Dict[str, Any]

class RAGSearchResponse(BaseModel):
    success: bool
    results: List[RAGSearchResult]
    query: str
    total_results: int
    structured_context: Optional[str] = None

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def prepare_rag_context(
    retrieved_chunks: List[Dict[str, Any]]
) -> str:
    """
    Prepare structured RAG context from retrieved chunks.
    Formats chunks with metadata and source information for LLM consumption.
    """
    context = []
    for idx, item in enumerate(retrieved_chunks):
        source = item.get('metadata', {}).get('source', '')
        source_info = f" (Source: {source})" if source else ""
        context.append(f"[{idx + 1}] {item['content']}{source_info}")
    
    return f"Context retrieved from knowledge base:\n\n" + "\n\n".join(context)

@router.post("/rag-search", response_model=RAGSearchResponse)
async def rag_search(request: RAGSearchRequest):
    """
    Perform vector similarity search on provided chunks.

    Receives query and chunk data from backend, performs similarity search,
    and returns relevant results.
    """
    try:
        # Validate input
        if not request.query.strip():
            raise ValidationError("Query cannot be empty", field="query")

        if not request.chunks:
            return RAGSearchResponse(
                success=True,
                results=[],
                query=request.query,
                total_results=0
            )

        # Generate query embedding
        logger.info(f"Generating embedding for query: {request.query[:50]}...")
        query_embedding = generate_embedding(request.query)

        if not query_embedding:
            raise ProcessingError("embedding generation", "Failed to generate query embedding")

        # Calculate similarities
        similarities = []
        for chunk in request.chunks:
            if not chunk.embedding:
                continue
            try:
                similarity = cosine_similarity(query_embedding, chunk.embedding)
                if similarity >= request.min_similarity:
                    similarities.append({
                        'content': chunk.content,
                        'similarity': float(similarity),
                        'metadata': chunk.metadata or {}
                    })
            except Exception as e:
                logger.warning(f"Error calculating similarity for chunk: {e}")
                continue

        # Sort by similarity and take top_k
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        top_results = similarities[:request.top_k]

        logger.info(f"RAG search completed: found {len(top_results)} results for query")

        # Prepare structured context from retrieved chunks
        structured_context = prepare_rag_context(top_results)

        return RAGSearchResponse(
            success=True,
            results=[RAGSearchResult(**result) for result in top_results],
            query=request.query,
            total_results=len(top_results),
            structured_context=structured_context
        )

    except ValidationError as e:
        logger.error(f"RAG search validation error: {e}")
        raise HTTPException(status_code=400, detail=e.to_error_response())
    except ProcessingError as e:
        logger.error(f"RAG search processing error: {e}")
        raise HTTPException(status_code=500, detail=e.to_error_response())
    except Exception as e:
        logger.error(f"Unexpected error in RAG search: {e}")
        error = ProcessingError("rag search", "unexpected error", details=str(e))
        raise HTTPException(status_code=500, detail=error.to_error_response())