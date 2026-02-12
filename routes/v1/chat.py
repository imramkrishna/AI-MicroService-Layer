from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, ValidationError
import json
import time
from ai.model import call_streaming_model
from ai.prompts import build_system_prompt
from ai.query_analyzer import analyze_query_cached
from ai.tools import init_tools_lazy
from lib.error_utils import (
    ValidationError as ValError, ProcessingError, ModelError
)
from typing import Dict, List, Any, Optional
import logging
logger = logging.getLogger(__name__)


router = APIRouter()

def process_message_parts(parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Process message parts to extract content for AI model input."""
    content_parts = []

    for part in parts:
        part_type = part.get("type")
        if part_type == "text":
            content_parts.append({"type": "text", "text": part.get("text", "")})
        elif part_type == "tool-invocation":
            tool_invocation = part.get("toolInvocation", {})
            tool_call_id = tool_invocation.get("toolCallId")
            tool_name = tool_invocation.get("toolName")
            state = tool_invocation.get("state", "call")
            args = tool_invocation.get("args")
            result = tool_invocation.get("result")

            if state == "result":
                content_parts.append({
                    "type": "tool-result",
                    "toolCallId": tool_call_id,
                    "toolName": tool_name,
                    "result": result,
                })
            else:
                content_parts.append({
                    "type": "tool-call",
                    "toolCallId": tool_call_id,
                    "toolName": tool_name,
                    "args": args,
                })

    return content_parts

def build_attachment_info(attachments: List[Dict[str, Any]]) -> str:
    """Build attachment information string for RAG context."""
    if not attachments:
        return ""

    file_attachments = [a for a in attachments if a.get("type") == "file"]
    project_attachments = [a for a in attachments if a.get("type") == "project"]

    attachment_info = ""
    if file_attachments:
        file_ids = [a.get("id") for a in file_attachments]
        file_names = [a.get("name", "") for a in file_attachments]
        attachment_info += f"\n\n[ATTACHED FILES: {', '.join(file_ids)}]\n[FILE NAMES: {', '.join(file_names)}]"

    if project_attachments:
        project_ids = [a.get("id") for a in project_attachments]
        project_names = [a.get("name", "") for a in project_attachments]
        attachment_info += f"\n\n[ATTACHED PROJECTS: {', '.join(project_ids)}]\n[PROJECT NAMES: {', '.join(project_names)}]"

    return attachment_info

def convert_message_to_core_format(db_message: Dict[str, Any]) -> Dict[str, Any]:
    """Convert database message to format suitable for AI model."""
    content_parts = []

    # Process parts array to preserve tool context
    parts = db_message.get("parts", [])
    if parts:
        content_parts.extend(process_message_parts(parts))

    # Fallback to content field if parts is empty
    if not content_parts and db_message.get("content"):
        content_parts.append({"type": "text", "text": db_message["content"]})

    # Add attachment metadata
    attachments = db_message.get("attachments", [])
    if attachments:
        attachment_info = build_attachment_info(attachments)
        if attachment_info:
            content_parts.append({"type": "text", "text": attachment_info})

    # If we only have text parts, simplify to string content
    has_only_text = len(content_parts) > 0 and all(p.get("type") == "text" for p in content_parts)
    if has_only_text:
        return {
            "id": db_message["id"],
            "role": db_message["role"],
            "content": "".join(p.get("text", "") for p in content_parts),
            "parts": content_parts,
        }

    return {
        "id": db_message["id"],
        "role": db_message["role"],
        "content": content_parts,
        "parts": content_parts,
    }

class ToolCall(BaseModel):
    id: str
    name: str
    args: dict
    state: str = "running"  # "running" | "result" | "error"
    result: dict = None

class Message(BaseModel):
    id: str
    role: str  # "user" | "assistant" | "system" | "tool"
    content: str
    toolCalls: Optional[list[ToolCall]] = None
    attachments: Optional[list] = None
    reasoning: Optional[str] = None

class ToolkitConfig(BaseModel):
    slug: str
    isConnected: bool

class ChatRequest(BaseModel):
    messages: list[Message]
    id: str
    provider: Optional[str] = None
    enabledToolkits: Optional[list[ToolkitConfig]] = None
    user_id: str  # Authenticated user context
    tools_config: Optional[Dict[str, Any]] = None
    user_preferences: Optional[Dict[str, Any]] = None
    user_context: Optional[Dict[str, Any]] = None
    rag_context: Optional[Dict[str, Any]] = None
    memory_context: Optional[List[Dict[str, Any]]] = None
    chunk_data: Optional[List[Dict[str, Any]]] = None

@router.post("/chat")
async def chat(chat_request: ChatRequest, request: Request):
    try:
        # Validate required fields
        if not chat_request.id or not chat_request.messages:
            error = ValError("Missing required fields", field="id or messages")
            error.log_error()
            return JSONResponse(status_code=400, content=error.to_error_response())

        user_id = chat_request.user_id
        chat_id = chat_request.id

        # Analyze user query for prompt customization and tool loading
        user_message = None
        has_attachments = False
        for msg in chat_request.messages:
            if msg.role == "user":
                user_message = msg.content
                if msg.attachments:
                    has_attachments = True
        
        # Overlap query analysis with initial tool loading
        import asyncio
        
        # Start query classification immediately (async)
        classification_task = None
        if user_message:
            classification_task = asyncio.create_task(
                asyncio.to_thread(analyze_query_cached, user_message, has_attachments)
            )
        
        # Start loading base tools immediately (memory tools) - don't wait for classification
        mcp_tools = chat_request.tools_config.get('mcp_tools') if chat_request.tools_config else None

        # Initialize tools using centralized lazy initialization
        tool_start = time.time()
        if classification_task:
            query_analysis = await classification_task
            
            # Log classification results
            classification_time = round((time.time() - tool_start) * 1000, 2)
            if 'input_tokens' in query_analysis and 'output_tokens' in query_analysis and 'total_tokens' in query_analysis:
                logger.info(f"Query classification completed in {classification_time}ms. "
                            f"Usage: {query_analysis['input_tokens']} in, {query_analysis['output_tokens']} out, {query_analysis['total_tokens']} total. "
                            f"Result: {json.dumps(query_analysis)}")
            else:
                logger.info(f"Query classification completed in {classification_time}ms. "
                            f"Result: {json.dumps(query_analysis)}")
            
            # Use centralized tool initialization
            tools = await init_tools_lazy(
                user_id=user_id,
                chat_id=chat_id,
                mcp_tools=mcp_tools,
                chunk_data=chat_request.chunk_data,
                memory_context=chat_request.memory_context,
                needs_files=query_analysis.get("needs_files", False),
                needs_rag=query_analysis.get("needs_rag", False),
                needs_integrations=query_analysis.get("needs_integrations", False),
                needs_web=query_analysis.get("needs_web", False),
                memory_limit=query_analysis.get("memory_limit", 3)  # Use dynamically determined memory limit
            )
        else:
            # If no classification task (no user message), load only base memory tools
            tools = await init_tools_lazy(
                user_id=user_id,
                chat_id=chat_id,
                mcp_tools=mcp_tools,
                chunk_data=chat_request.chunk_data,
                memory_context=chat_request.memory_context,
                needs_files=False,
                needs_rag=False,
                needs_integrations=False,
                needs_web=False,
                memory_limit=3  # Default memory limit if no query analysis
            )
        
        tool_time = round((time.time() - tool_start) * 1000, 2)
        logger.info(f"Tools initialized in {tool_time}ms. Loaded tools: {list(tools.keys())}")

        # If no user message or tools already cached, set query_analysis to None
        if 'query_analysis' not in locals():
            query_analysis = None

        # Build prompt
        try:
            # Prepare available tools description for prompt
            available_tools = {}
            for tool_name, tool_info in tools.items():
                available_tools[tool_name] = {
                    "description": tool_info["declaration"]["function_declarations"][0]["description"]
                }
            
            prompt = build_system_prompt(
                chat_request.user_preferences or {}, 
                "current_utc_time",
                chat_request.user_context,
                available_tools=available_tools,
                query_analysis=query_analysis
            )
        except Exception as e:
            error = ProcessingError("build system prompt", "prompt generation failed", details=str(e))
            error.log_error()
            return JSONResponse(status_code=500, content=error.to_error_response())

        # Process messages for model input
        messages = []
        for msg in chat_request.messages:
            if msg.role != 'tool':  # Skip tool messages for model input
                content = msg.content or ""
                messages.append({
                    "role": msg.role,
                    "content": content
                })

        # Call model with streaming
        async def generate():
            try:
                assistant_content = ""
                tool_calls = []
                current_usage = None
                
                # Cache key for tool call results to avoid redundant API calls
                tool_call_cache = {}

                async for line in call_streaming_model(prompt, messages, tools):
                    data = json.loads(line.strip())

                    if data["type"] == "text":
                        assistant_content += data["content"]
                        # Yield as type 0: text delta
                        yield f'0:{json.dumps(data["content"])}\n'

                    elif data["type"] == "reasoning":
                        # Yield as type 2: reasoning delta
                        yield f'2:{json.dumps(data["content"])}\n'

                    elif data["type"] == "tool_call":
                        # Check cache for tool call results
                        tool_call_key = f"{data.get('toolCallId')}-{data.get('toolName')}-{str(data.get('args'))}"
                        if tool_call_key in tool_call_cache:
                            # Use cached result
                            cached_result = tool_call_cache[tool_call_key]
                            yield f'a:{json.dumps({"toolCallId": data.get("toolCallId"), "result": cached_result})}\n'
                        else:
                            tool_calls.append(data)
                            # Yield as type 9: tool call
                            yield f'9:{json.dumps({"toolCallId": data.get("toolCallId"), "toolName": data.get("toolName"), "args": data.get("args")})}\n'

                    elif data["type"] == "tool_result":
                        # Cache tool result for future use
                        tool_call_key = f"{data.get('toolCallId')}-{data.get('toolName')}-{str(data.get('args'))}"
                        tool_call_cache[tool_call_key] = data.get("result")
                        # Yield as type a: tool result
                        yield f'a:{json.dumps({"toolCallId": data.get("toolCallId"), "result": data.get("result")})}\n'

                    elif data["type"] == "usage":
                        current_usage = data["usage"]
                        #if current_usage.get("output_tokens", 0) > 10000:
                        #    yield f'0:{json.dumps("Response truncated due to token limit.")}\n'
                        #    break
                        yield line  # Keep as is

                    else:
                        yield line

                if current_usage:
                    logger.info(f"Chat complete. Usage: {json.dumps(current_usage)}")

            except Exception as e:
                error = ModelError("streaming model", "call_streaming_model", details=str(e))
                error.log_error()
                yield json.dumps({"type": "error", "content": error.to_error_response()}) + "\n"

        return StreamingResponse(generate(), media_type="text/plain")

    except ValidationError as e:
        error = ValError("Request validation error", details=str(e))
        error.log_error()
        return JSONResponse(status_code=400, content=error.to_error_response())
    except Exception as e:
        error = ProcessingError("Unexpected chat error", details=str(e))
        error.log_error()
        return JSONResponse(status_code=500, content=error.to_error_response())