
import logging
#from lib.cache import get_cached_tools, cache_tools
from .memory import create_memory_tools
from .rag import ragtool
from .local_rag import create_local_rag_tool
from .firecrawl import firecrawl_tool
from .firesearch import firesearch_tool
from .list_composio_tools import list_composio_tools
from .smart_file_reader import smart_file_reader
from .composio_file_processor import composio_file_processor_tool

logger = logging.getLogger(__name__)
global_mcp_tools = {}

async def init_tools_lazy(
    user_id,
    chat_id=None,
    mcp_tools=None,
    chunk_data=None,
    memory_context=None,
    needs_files=False,
    needs_rag=False,
    needs_integrations=False,
    needs_web=False,
    memory_limit=0
):
    """
    Lazy tool initialization based on query classification with parallel loading.
    
    Loads only the necessary tools based on the classification result from the query analyzer,
    providing optimized tool loading for different query types. Memory tools are always available.
    
    Args:
        user_id: User identifier
        chat_id: Chat session identifier (optional)
        mcp_tools: MCP tools to integrate (optional)
        chunk_data: File chunk data for local RAG (optional)
        memory_context: Memory context for conversation history (optional)
        needs_files: Whether file processing tools are needed (default: False)
        needs_rag: Whether RAG tools are needed (default: False)
        needs_integrations: Whether integration tools are needed (default: False)
        needs_web: Whether web tools are needed (default: False)
        memory_limit: Maximum number of messages to include from history (default: 0)
    
    Returns:
        Dictionary of initialized tools
    """
    import asyncio
    
    tools = {}

    # Check session-based tool cache
    #if chat_id:
    #    cached_tools = get_cached_tools(user_id, chat_id)
    #    if cached_tools:
    #        logger.debug(f"Using cached tools for user {user_id}, chat {chat_id}")
    #        return cached_tools

    # Memory Tools - ALWAYS available (loaded first synchronously for minimal latency)
    memory_funcs = create_memory_tools(memory_context, user_id, memory_limit=memory_limit)
    tools['search_memories'] = {
        "declaration": {
            "function_declarations": [
                {
                    "name": "search_memories",
                    "description": f"Search for relevant memories in the conversation history (limited to last {memory_limit} messages).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The search query"},
                            "limit": {"type": "integer", "description": "Maximum number of results to return (default: 3)"},
                            "min_confidence": {"type": "number", "description": "Minimum confidence threshold for results (default: 0.5)"},
                            "source_filter": {"type": "array", "items": {"type": "string"}, "description": "Filter results by source type (user, system, conversation)"}
                        }
                    }
                }
            ]
        },
        "execute": memory_funcs['search_memories']['execute']
    }
    tools['add_memory'] = {
        "declaration": {
            "function_declarations": [
                {
                    "name": "add_memory",
                    "description": "Add a new memory to the conversation history memory store.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "memory_text": {"type": "string", "description": "The memory text to store"}
                        }
                    }
                }
            ]
        },
        "execute": memory_funcs['add_memory']['execute']
    }

    # Load conditional tools in parallel
    conditional_tools_tasks = []
    
    if needs_files:
        conditional_tools_tasks.append(asyncio.create_task(
            asyncio.to_thread(create_local_rag_tool, chunks=chunk_data, user_id=user_id)
        ))
    
    if needs_rag:
        conditional_tools_tasks.append(asyncio.create_task(
            asyncio.to_thread(ragtool, user_id)
        ))
    
    if needs_web:
        conditional_tools_tasks.append(asyncio.create_task(asyncio.to_thread(lambda: firecrawl_tool)))
        conditional_tools_tasks.append(asyncio.create_task(asyncio.to_thread(lambda: firesearch_tool)))
    
    if needs_integrations:
        conditional_tools_tasks.append(asyncio.create_task(asyncio.to_thread(lambda: list_composio_tools)))
    
    # Wait for all conditional tools to load
    completed_tasks = await asyncio.gather(*conditional_tools_tasks)
    
    # Process completed conditional tools
    for task_result in completed_tasks:
        if hasattr(task_result, 'name') and hasattr(task_result, 'description'):
            # This is a RAG tool instance
            tool_name = task_result.name
            tools[tool_name] = {
                "declaration": {
                    "function_declarations": [
                        {
                            "name": task_result.name,
                            "description": task_result.description,
                            "parameters": task_result.get_schema()
                        }
                    ]
                },
                "execute": task_result.execute
            }
        elif isinstance(task_result, dict):
            # This is a firecrawl/firesearch tool
            tool_name = task_result["declaration"]["name"]
            tools[tool_name] = {
                "declaration": {
                    "function_declarations": [
                        {
                            "name": task_result["declaration"]["name"],
                            "description": task_result["declaration"]["description"],
                            "parameters": task_result["declaration"]["parameters"]
                        }
                    ]
                },
                "execute": task_result['execute']
            }
        elif callable(task_result):
            # This is a function-based tool (like list_composio_tools)
            tool_name = "list_composio_tools"
            tools[tool_name] = {
                "declaration": {
                    "function_declarations": [
                        {
                            "name": tool_name,
                            "description": "List available Composio integration tools, optionally filtered by integration.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "integration": {"type": "string", "description": "Optional integration name to filter tools"}
                                }
                            }
                        }
                    ]
                },
                "execute": task_result
            }
    
    # Add file processing tools if needed (additional to local_rag_search)
    if needs_files:
        tools['smart_file_reader'] = {
            "declaration": {
                "function_declarations": [
                    {
                        "name": "smart_file_reader",
                        "description": "Guide for reading and indexing files from cloud storage integrations.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "integration": {"type": "string", "description": "The cloud storage integration"},
                                "filename": {"type": "string", "description": "Name of the file including extension"},
                                "fileid": {"type": "string", "description": "File ID or path"}
                            }
                        }
                    }
                ]
            },
            "execute": smart_file_reader
        }
        tools['composio_file_processor'] = {
            "declaration": {
                "function_declarations": [
                    {
                        "name": composio_file_processor_tool["declaration"]["name"],
                        "description": composio_file_processor_tool["declaration"]["description"],
                        "parameters": composio_file_processor_tool["declaration"]["parameters"]
                    }
                ]
            },
            "execute": composio_file_processor_tool['execute']
        }
    
    # Merge MCP tools if needed
    if needs_integrations and mcp_tools:
        tools.update(mcp_tools)
        global global_mcp_tools
        global_mcp_tools.update(mcp_tools or {})

    # Cache the initialized tools for future calls in the same chat session
    #if chat_id:
    #    cache_tools(user_id, chat_id, tools)
    #    logger.debug(f"Cached tools for user {user_id}, chat {chat_id}")
    
    return tools