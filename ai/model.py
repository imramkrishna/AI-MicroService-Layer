
import google.genai as genai
from mistralai import Mistral
import os
import sys
from config import GOOGLE_API_KEY, MISTRAL_API_KEY, AI_MODEL, GEMINI_FLASH_MODEL, GEMINI_FLASH_LITE_MODEL, MISTRAL_LARGE_MODEL
import json
import time
import logging
from abc import ABC, abstractmethod
from lib.error_utils import ModelError

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

logger = logging.getLogger(__name__)

# Initialize clients
gemini_client = genai.Client(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None
mistral_client = Mistral(api_key=MISTRAL_API_KEY) if MISTRAL_API_KEY else None

class Provider(ABC):
    """Abstract base class for AI model providers."""

    @abstractmethod
    def stream_text(self, system_prompt, messages, tools, options=None):
        """Stream text generation with tool calling support."""
        pass

    @abstractmethod
    def generate_content(self, prompt, model=None, options=None):
        """Generate content synchronously without streaming."""
        pass

class GoogleProvider(Provider):
    def __init__(self, client):
        self.client = client

    async def stream_text(self, system_prompt, messages, tools, options=None):
        options = options or {}
        #thinking_budget = options.get("thinking_budget", 8192)
        tool_declarations = [tool["declaration"] for tool in tools.values() if tool.get("declaration")] if tools else None

        # Convert messages to Gemini format
        contents = []
        for msg in messages:
            if msg["role"] == "user":
                contents.append({"role": "user", "parts": [{"text": msg["content"]}]})
            elif msg["role"] == "assistant":
                contents.append({"role": "model", "parts": [{"text": msg["content"]}]})

        tool_call_count = 0
        max_tool_calls = 50
        started_at = time.time()
        total_input_tokens = 0
        total_output_tokens = 0

        while True:
            try:
                model = GEMINI_FLASH_MODEL
                
                # Create streaming response
                response_stream = self.client.models.generate_content_stream(
                    model=model,
                    contents=contents,
                    config={
                        "system_instruction": system_prompt,
                        "tools": tool_declarations,
                        "temperature": 0.5,
                        "seed": 98,
                    },
                )
            except Exception as e:
                error = ModelError("gemini", "stream_text", details=str(e))
                error.log_error()
                yield json.dumps({"type": "error", "content": error.to_error_response()}) + "\n"
                yield json.dumps({"type": "usage", "usage": {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens, 'total_tokens': total_input_tokens + total_output_tokens, 'completion_time_ms': int((time.time() - started_at) * 1000)}}) + "\n"
                return

            has_function_calls = False
            current_function_calls = []
            accumulated_text = ""
            accumulated_thinking = ""
            final_usage = None

            # Process the async stream
            try:
                for chunk in response_stream:
                    # Yield text if present
                    if chunk.text:
                        accumulated_text += chunk.text
                        yield json.dumps({"type": "text", "content": chunk.text}) + "\n"

                    # Yield reasoning if present
                    if hasattr(chunk, 'thinking') and chunk.thinking:
                        accumulated_thinking += chunk.thinking
                        yield json.dumps({"type": "reasoning", "content": chunk.thinking}) + "\n"

                    # Collect function calls from response parts
                    if chunk.candidates and len(chunk.candidates) > 0:
                        candidate = chunk.candidates[0]
                        if hasattr(candidate, 'content') and candidate.content and hasattr(candidate.content, 'parts'):
                            for part in candidate.content.parts:
                                if hasattr(part, 'function_call') and part.function_call:
                                    has_function_calls = True
                                    call = part.function_call
                                    current_function_calls.append(call)
                                    tool_call_count += 1
                                    if tool_call_count > max_tool_calls:
                                        yield json.dumps({"type": "text", "content": 'Error: Maximum tool calls exceeded. Stopping to prevent infinite loop.'}) + "\n"
                                        yield json.dumps({"type": "usage", "usage": {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens, 'total_tokens': total_input_tokens + total_output_tokens, 'completion_time_ms': int((time.time() - started_at) * 1000)}}) + "\n"
                                        return
                                    yield json.dumps({"type": "tool_call", "toolCallId": f'call_{tool_call_count}', "toolName": call.name, "args": dict(call.args)}) + "\n"

                    # Update usage from chunk
                    if hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                        final_usage = chunk.usage_metadata

            except Exception as e:
                logger.error(f"Error processing gemini response stream: {e}")
                yield json.dumps({"type": "text", "content": f" [System Error: {str(e)}]"}) + "\n"
                return

            # Update total usage
            if final_usage:
                total_input_tokens += final_usage.prompt_token_count or 0
                total_output_tokens += final_usage.candidates_token_count or 0

            # If no function calls, we're done
            if not has_function_calls:
                break

            # Execute collected function calls and append to contents
            error_history = {}
            max_retries = 3
            
            for call in current_function_calls:
                tool_name = call.name
                args = dict(call.args)
                
                # Track errors to prevent infinite loops
                error_key = f"{tool_name}_{str(args)}"
                
                if tool_name in tools:
                    try:
                        result = await tools[tool_name]["execute"](**args)
                        yield json.dumps({"type": "tool_result", "toolCallId": f'call_{tool_call_count}', "result": result}) + "\n"
                        # Append to contents in correct Gemini format
                        contents.append({"role": "model", "parts": [{"function_call": {"name": tool_name, "args": args}}]})
                        contents.append({"role": "user", "parts": [{"function_response": {"name": tool_name, "response": result}}]})
                    except Exception as e:
                        error_result = {"error": str(e)}
                        yield json.dumps({"type": "tool_result", "toolCallId": f'call_{tool_call_count}', "result": error_result}) + "\n"
                        contents.append({"role": "model", "parts": [{"function_call": {"name": tool_name, "args": args}}]})
                        contents.append({"role": "user", "parts": [{"function_response": {"name": tool_name, "response": error_result}}]})
                        
                        # Track error for loop detection
                        if error_key in error_history:
                            error_history[error_key] += 1
                            if error_history[error_key] >= max_retries:
                                yield json.dumps({"type": "text", "content": f'Error: Tool {tool_name} failed with the same error {max_retries} times. Stopping to prevent infinite loop.'}) + "\n"
                                yield json.dumps({"type": "usage", "usage": {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens, 'total_tokens': total_input_tokens + total_output_tokens, 'completion_time_ms': int((time.time() - started_at) * 1000)}}) + "\n"
                                return
                        else:
                            error_history[error_key] = 1
                else:
                    error_result = {"error": f"Tool {tool_name} not found"}
                    yield json.dumps({"type": "tool_result", "toolCallId": f'call_{tool_call_count}', "result": error_result}) + "\n"
                    contents.append({"role": "model", "parts": [{"function_call": {"name": tool_name, "args": args}}]})
                    contents.append({"role": "user", "parts": [{"function_response": {"name": tool_name, "response": error_result}}]})

        # Record final token usage
        completion_time_ms = int((time.time() - started_at) * 1000)
        yield json.dumps({"type": "usage", "usage": {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens, 'total_tokens': total_input_tokens + total_output_tokens, 'completion_time_ms': completion_time_ms}}) + "\n"

    def generate_content(self, prompt, model=None, options=None):
        model = model or GEMINI_FLASH_LITE_MODEL
        options = options or {}
        temperature = options.get("temperature", 0.5)

        try:
            response = self.client.models.generate_content(
                model=model,
                contents=[{"parts": [{"text": prompt}]}],
                config={
                    "temperature": temperature
                }
            )
            # Return both text and usage metadata if available
            if hasattr(response, 'usage_metadata'):
                return response.text, {
                    'input_tokens': response.usage_metadata.prompt_token_count,
                    'output_tokens': response.usage_metadata.candidates_token_count,
                    'total_tokens': response.usage_metadata.total_token_count
                }
            return response.text, None
        except Exception as e:
            raise ValueError(f"Failed to generate content with Gemini: {str(e)}")

class MistralProvider(Provider):
    def __init__(self, client):
        self.client = client

    async def stream_text(self, system_prompt, messages, tools, options=None):

        started_at = time.time()
        total_input_tokens = 0
        total_output_tokens = 0

        # Convert messages to Mistral format
        mistral_messages = []
        for msg in messages:
            if msg["role"] == "user":
                mistral_messages.append({"role": "user", "content": msg["content"]})
            elif msg["role"] == "assistant":
                mistral_messages.append({"role": "assistant", "content": msg["content"]})

        # Add system prompt as first message
        mistral_messages.insert(0, {"role": "system", "content": system_prompt})

        try:
            response = await self.client.chat.complete(
                model=MISTRAL_LARGE_MODEL,
                messages=mistral_messages,
                temperature=0.5,
                stream=True
            )

            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    yield json.dumps({"type": "text", "content": text}) + "\n"

            completion_time_ms = int((time.time() - started_at) * 1000)
            yield json.dumps({"type": "usage", "usage": {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens, 'total_tokens': total_input_tokens + total_output_tokens, 'completion_time_ms': completion_time_ms}}) + "\n"

        except Exception as e:
            yield json.dumps({"type": "text", "content": f'Error calling Mistral model: {str(e)}'}) + "\n"
            yield json.dumps({"type": "usage", "usage": {'input_tokens': total_input_tokens, 'output_tokens': total_output_tokens, 'total_tokens': total_input_tokens + total_output_tokens, 'completion_time_ms': int((time.time() - started_at) * 1000)}}) + "\n"

    def generate_content(self, prompt, model=None, options=None):
        model = model or MISTRAL_LARGE_MODEL
        options = options or {}
        temperature = options.get("temperature", 0.5)

        try:
            response = self.client.chat.complete(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature
            )
            # Return both text and usage metadata if available
            if hasattr(response, 'usage'):
                return response.choices[0].message.content, {
                    'input_tokens': response.usage.prompt_tokens,
                    'output_tokens': response.usage.completion_tokens,
                    'total_tokens': response.usage.total_tokens
                }
            return response.choices[0].message.content, None
        except Exception as e:
            raise ValueError(f"Failed to generate content with Mistral: {str(e)}")

# Initialize providers
providers = {
    "gemini": GoogleProvider(gemini_client) if gemini_client else None,
    "mistral": MistralProvider(mistral_client) if mistral_client else None
}

async def call_streaming_model(system_prompt, messages, tools, model=None):
    """
    Call AI model with iterative tool calling loop to match ai-sdk streamText behavior.
    Supports Gemini and Mistral models with automatic fallback.
    Yields lines in format: type:json_payload\n
    Continues generating until no more tool calls or max calls reached.
    """
    model = AI_MODEL or model

    # Try primary model, fallback to secondary if available
    if model == "mistral" and providers["mistral"]:
        try:
            async for chunk in providers["mistral"].stream_text(system_prompt, messages, tools):
                yield chunk
            return
        except Exception as e:
            logger.warning(f"Mistral model failed: {e}, falling back to Gemini")
            if providers["gemini"]:
                async for chunk in providers["gemini"].stream_text(system_prompt, messages, tools):
                    yield chunk
                return

    # Default to Gemini or fallback
    if providers["gemini"]:
        try:
            async for chunk in providers["gemini"].stream_text(system_prompt, messages, tools):
                yield chunk
            return
        except Exception as e:
            logger.warning(f"Gemini model failed: {e}, falling back to Mistral")
            if providers["mistral"]:
                async for chunk in providers["mistral"].stream_text(system_prompt, messages, tools):
                    yield chunk
                return

    # No models available
    error = ModelError("all_models", "no_available_models", fallback_available=False)
    error.log_error()
    yield json.dumps({"type": "error", "content": error.to_error_response()}) + "\n"
    yield json.dumps({"type": "usage", "usage": {'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0, 'completion_time_ms': 0}}) + "\n"

def call_model(prompt, model=None, options=None):
    """
    Call AI model synchronously for content generation.
    Supports Gemini and Mistral models with automatic fallback.

    Returns:
        tuple: (text_response, usage_metadata) where usage_metadata is a dict with
        input_tokens, output_tokens, and total_tokens, or None if not available.
    """
    model = model or AI_MODEL
    start_time = time.time()
    operation_id = f"call_model_{int(start_time * 1000)}"

    logger.info(f"[{operation_id}] Starting AI model call - model: {model}, prompt_length: {len(prompt)}")

    # Try primary model, fallback to secondary if available
    if model == "mistral" and providers["mistral"]:
        try:
            result = providers["mistral"].generate_content(prompt, model, options)
            duration = time.time() - start_time
            text, usage = result
            usage_info = usage or {}
            logger.info(f"[{operation_id}] AI call successful - provider: mistral, duration: {duration:.2f}s, "
                       f"input_tokens: {usage_info.get('input_tokens', 'N/A')}, "
                       f"output_tokens: {usage_info.get('output_tokens', 'N/A')}, "
                       f"total_tokens: {usage_info.get('total_tokens', 'N/A')}")
            return result
        except Exception as e:
            logger.warning(f"[{operation_id}] Mistral model failed: {e}, falling back to Gemini")
            if providers["gemini"]:
                try:
                    result = providers["gemini"].generate_content(prompt, model, options)
                    duration = time.time() - start_time
                    text, usage = result
                    usage_info = usage or {}
                    logger.info(f"[{operation_id}] AI call successful (fallback) - provider: gemini, duration: {duration:.2f}s, "
                               f"input_tokens: {usage_info.get('input_tokens', 'N/A')}, "
                               f"output_tokens: {usage_info.get('output_tokens', 'N/A')}, "
                               f"total_tokens: {usage_info.get('total_tokens', 'N/A')}")
                    return result
                except Exception as e2:
                    duration = time.time() - start_time
                    logger.error(f"[{operation_id}] AI call failed - all providers failed, duration: {duration:.2f}s, errors: mistral={e}, gemini={e2}")
                    raise ValueError(f"No AI models available: {e2}")

    # Default to Gemini or fallback
    if providers["gemini"]:
        try:
            result = providers["gemini"].generate_content(prompt, model, options)
            duration = time.time() - start_time
            text, usage = result
            usage_info = usage or {}
            logger.info(f"[{operation_id}] AI call successful - provider: gemini, duration: {duration:.2f}s, "
                       f"input_tokens: {usage_info.get('input_tokens', 'N/A')}, "
                       f"output_tokens: {usage_info.get('output_tokens', 'N/A')}, "
                       f"total_tokens: {usage_info.get('total_tokens', 'N/A')}")
            return result
        except Exception as e:
            logger.warning(f"[{operation_id}] Gemini model failed: {e}, falling back to Mistral")
            if providers["mistral"]:
                try:
                    result = providers["mistral"].generate_content(prompt, model, options)
                    duration = time.time() - start_time
                    text, usage = result
                    usage_info = usage or {}
                    logger.info(f"[{operation_id}] AI call successful (fallback) - provider: mistral, duration: {duration:.2f}s, "
                               f"input_tokens: {usage_info.get('input_tokens', 'N/A')}, "
                               f"output_tokens: {usage_info.get('output_tokens', 'N/A')}, "
                               f"total_tokens: {usage_info.get('total_tokens', 'N/A')}")
                    return result
                except Exception as e2:
                    duration = time.time() - start_time
                    logger.error(f"[{operation_id}] AI call failed - all providers failed, duration: {duration:.2f}s, errors: gemini={e}, mistral={e2}")
                    raise ValueError(f"No AI models available: {e2}")

    # No models available
    duration = time.time() - start_time
    logger.error(f"[{operation_id}] AI call failed - no models available, duration: {duration:.2f}s")
    raise ValueError("No AI models available")

def call_model_for_title(prompt, model=None, options=None):
    """
    Call AI model to generate a chat title.
    Uses a lightweight model for quick title generation.
    """
    model = "gemini" 
    options = options or {"temperature": 0.3}

    try:
        return call_model(prompt, model, options).strip()
    except Exception as e:
        logger.error(f"Failed to generate title: {e}")
        return None