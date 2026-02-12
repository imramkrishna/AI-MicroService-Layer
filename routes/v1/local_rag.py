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

class LocalRAGSearchRequest(BaseModel):
    query: str
    chunks: List[ChunkData]
    project_ids: Optional[List[str]] = None
    file_ids: Optional[List[str]] = None
    top_k: int = 5
    min_similarity: float = 0.4

class LocalRAGSearchResult(BaseModel):
    content: str
    similarity: float
    metadata: Dict[str, Any]

class LocalRAGSearchResponse(BaseModel):
    success: bool
    results: List[LocalRAGSearchResult]
    query: str
    total_results: int

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

@router.post("/local-rag-search", response_model=LocalRAGSearchResponse)
async def local_rag_search(request: LocalRAGSearchRequest):
    """
    Perform vector similarity search on provided chunks with optional project and file filtering.

    Receives query, chunk data, and optional project/file IDs from backend, performs similarity search,
    and returns relevant results filtered by the specified projects and/or files.
    """
    try:
        # Validate input
        if not request.query.strip():
            raise ValidationError("Query cannot be empty", field="query")

        if not request.chunks:
            return LocalRAGSearchResponse(
                success=True,
                results=[],
                query=request.query,
                total_results=0
            )

        # Filter chunks by project_ids if provided
        if request.project_ids:
            request.chunks = [
                chunk for chunk in request.chunks 
                if chunk.metadata and chunk.metadata.get("project_id") in request.project_ids
            ]

        # Filter chunks by file_ids if provided
        if request.file_ids:
            request.chunks = [
                chunk for chunk in request.chunks 
                if chunk.metadata and chunk.metadata.get("file_id") in request.file_ids
            ]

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

        logger.info(f"Local RAG search completed: found {len(top_results)} results for query")

        return LocalRAGSearchResponse(
            success=True,
            results=[LocalRAGSearchResult(**result) for result in top_results],
            query=request.query,
            total_results=len(top_results)
        )

    except ValidationError as e:
        logger.error(f"Local RAG search validation error: {e}")
        raise HTTPException(status_code=400, detail=e.to_error_response())
    except ProcessingError as e:
        logger.error(f"Local RAG search processing error: {e}")
        raise HTTPException(status_code=500, detail=e.to_error_response())
    except Exception as e:
        logger.error(f"Unexpected error in Local RAG search: {e}")
        error = ProcessingError("local rag search", "unexpected error", details=str(e))
        raise HTTPException(status_code=500, detail=error.to_error_response())