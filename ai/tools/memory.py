import uuid
import os
import sys
import logging
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from supermemory import AsyncSupermemory
    SUPERMEMORY_AVAILABLE = True
except ImportError:
    SUPERMEMORY_AVAILABLE = False

logger = logging.getLogger(__name__)

class MemoryItem(BaseModel):
    """Structured memory item with detailed typing"""
    id: str = Field(..., description="Unique identifier for the memory")
    text: str = Field(..., description="Content of the memory")
    user_id: str = Field(..., description="User associated with this memory")
    created_at: datetime = Field(default_factory=datetime.now, description="When the memory was created")
    updated_at: datetime = Field(default_factory=datetime.now, description="When the memory was last updated")
    source: Literal["user", "system", "conversation"] = Field("user", description="Source of the memory")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Confidence score for the memory")
    tags: List[str] = Field(default_factory=list, description="Tags associated with the memory")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

class SearchMemoriesParameters(BaseModel):
    query: str = Field(..., description="Search query for memories")
    limit: int = Field(3, ge=1, le=100, description="Maximum number of results to return")
    min_confidence: float = Field(0.5, ge=0.0, le=1.0, description="Minimum confidence threshold")
    source_filter: Optional[List[Literal["user", "system", "conversation"]]] = Field(None, description="Filter by memory source")

class AddMemoryParameters(BaseModel):
    memory_text: str = Field(..., description="Text content of the memory to add")
    source: Literal["user", "system", "conversation"] = Field("user", description="Source of the memory")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Confidence score for the memory")
    tags: List[str] = Field(default_factory=list, description="Tags to associate with the memory")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata for the memory")

def create_memory_tools(memory_context: Optional[List[Dict[str, Any]]] = None, user_id: Optional[str] = None, memory_limit: int = 3) -> dict[str, dict]:
    client = None
    if SUPERMEMORY_AVAILABLE:
        from config import SUPERMEMORY_API_KEY
        client = AsyncSupermemory(api_key=SUPERMEMORY_API_KEY)

    async def search_memories_execute(query: str, limit: int = 3, min_confidence: float = 0.5, source_filter: Optional[List[str]] = None) -> dict:
        effective_limit = limit if limit > 0 else memory_limit
        
        if memory_context is not None:
            logger.info("Using local memory_context for search_memories")
            
            query_terms = set(query.lower().split())
            results = []
            
            for m in memory_context:
                memory_text = m.get('text', '').lower()
                memory_terms = set(memory_text.split())
                
                # Calculate overlap score
                overlap = len(query_terms & memory_terms)
                if overlap > 0 or any(term in memory_text for term in query_terms):
                    results.append(m)
            
            # Apply filters
            if source_filter:
                results = [m for m in results if m.get('source') in source_filter]
            
            results = [m for m in results if m.get('confidence', 1.0) >= min_confidence]
            
            # Limit results
            results = results[:effective_limit]
            
            # Filter out empty results
            results = [r for r in results if r.get('text', '').strip() != '']
            
            # Format as MemoryItem objects
            formatted_results = [
                MemoryItem(
                    id=str(i),
                    text=result.get('text', ''),
                    user_id=user_id or 'unknown',
                    source=result.get('source', 'user'),
                    confidence=result.get('confidence', 1.0),
                    tags=result.get('tags', []),
                    metadata=result.get('metadata', {})
                ).model_dump(mode='json')
                for i, result in enumerate(results)
            ]
            
            return {
                "success": True,
                "results": formatted_results,
                "count": len(formatted_results),
                "query": query,
                "filters_applied": {
                    "limit": effective_limit,
                    "min_confidence": min_confidence,
                    "source_filter": source_filter
                }
            }

        if not user_id:
            raise ValueError("user_id is required for memory search")

        if client:
            logger.info("Using Supermemory service for search_memories")
            
            try:
                resp = await client.search.execute(
                    q=query,
                    container_tags=[user_id],
                    limit=effective_limit
                )
            except Exception as e:
                logger.error(f"Supermemory search failed: {str(e)}")
                return {
                    "success": False,
                    "results": [],
                    "count": 0,
                    "query": query,
                    "error": str(e)
                }
            
            # Filter out empty results and apply limit
            filtered_memories = []
            for memory in resp.results:
                text = str(getattr(memory, "text", "") or getattr(memory, "memory", "") or getattr(memory, "content", "") or "")
                if text.strip() != '':
                    filtered_memories.append(memory)
                if len(filtered_memories) >= effective_limit:
                    break
            
            # Format results with confidence scores
            formatted_results = [
                MemoryItem(
                    id=getattr(memory, "id", None) or getattr(memory, "documentId", None) or str(uuid.uuid4()),
                    text=str(getattr(memory, "text", "") or getattr(memory, "memory", "") or getattr(memory, "content", "") or ""),
                    user_id=user_id,
                    source="system",
                    confidence=getattr(memory, "score", getattr(memory, "confidence", 1.0)),  # Use relevance score if available
                    tags=getattr(memory, "tags", []),
                    metadata=getattr(memory, "metadata", {})
                ).model_dump(mode='json')
                for memory in filtered_memories
            ]

            logger.info(f"Found {len(formatted_results)} memories for query: {query}")
            
            return {
                "success": True,
                "results": formatted_results,
                "count": len(formatted_results),
                "query": query
            }

        return {
            "success": True,
            "results": [],
            "count": 0,
            "query": query,
            "message": "No memory backend available"
        }



    async def add_memory_execute(memory_text: str, source: str = "user", confidence: float = 1.0, tags: List[str] = None, metadata: Dict[str, Any] = None) -> dict:
        if not user_id:
            raise ValueError("user_id is required for memory storage")

        # Validate confidence score
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be between 0.0 and 1.0")

        # Create memory item
        memory_item = MemoryItem(
            id=str(uuid.uuid4()),
            text=memory_text,
            user_id=user_id,
            source=source,
            confidence=confidence,
            tags=tags or [],
            metadata=metadata or {}
        )

        if memory_context is not None:
            logger.info("Using local memory_context for add_memory")
            memory_context.append(memory_item.model_dump(mode='json'))
            return {
                "success": True,
                "memory": memory_item.model_dump(mode='json'),
                "message": "Memory added to local context"
            }

        if client:
            logger.info("Using Supermemory service for add_memory")
            
            try:
                # Merge metadata properly
                final_metadata = metadata.copy() if metadata else {}
                final_metadata.update({
                    "source": source,
                    "confidence": confidence,
                    "tags": tags or []
                })
                
                await client.memories.add(
                    content=memory_text,
                    container_tags=[user_id],
                    metadata=final_metadata
                )
                logger.info(f"Memory stored in Supermemory for user {user_id}")

                return {
                    "success": True,
                    "memory": memory_item.model_dump(mode='json'),
                    "message": "Memory added to Supermemory service"
                }
            except Exception as e:
                logger.error(f"Failed to add memory to Supermemory: {str(e)}")
                return {
                    "success": False,
                    "error": str(e),
                    "memory": memory_item.model_dump(mode='json')
                }

        return {
            "success": False,
            "error": "No memory backend available",
            "memory": memory_item.model_dump(mode='json')
        }


    # Create a copy of the parameters schema to allow dynamic limit
    search_params_schema = SearchMemoriesParameters.model_json_schema()
    search_params_schema['properties']['limit']['default'] = memory_limit
    
    search_tool = {
        "declaration": {
            "name": "search_memories",
            "description": "Search for relevant memories using semantic search. Supports natural language queries to find contextually related information from conversation history.",
            "parameters": search_params_schema
        },
        "execute": search_memories_execute
    }

    add_tool = {
        "declaration": {
            "name": "add_memory",
            "description": "Store important information for future reference. Use this to remember user preferences, key facts, decisions, or any context that should persist across conversations.",
            "parameters": AddMemoryParameters.model_json_schema()
        },
        "execute": add_memory_execute
    }

    return {
        'search_memories': search_tool,
        'add_memory': add_tool
    }