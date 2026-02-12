import base64
import requests
import logging
import json
import uuid
import os
import sys
from typing import Optional
from pydantic import BaseModel
from lib.file_processing import process_file_to_chunks_and_embeddings
from lib.error_utils import processing_error, validation_error
from .base import tool

logger = logging.getLogger(__name__)

class ComposioFileProcessorParameters(BaseModel):
    download_response: dict
    integration_name: str
    filename: str
    userid: str
    folderid: Optional[str] = None

def get_mime_type_from_file_name(file_name: str) -> str:
    extension = file_name.split('.')[-1].lower() if '.' in file_name else ''

    mime_type_map = {
        'pdf': "application/pdf",
        'docx': "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        'doc': "application/msword",
        'pptx': "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        'ppt': "application/vnd.ms-powerpoint",
        'xlsx': "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        'xls': "application/vnd.ms-excel",
        'csv': "text/csv",
        'txt': "text/plain",
        'md': "text/markdown",
        'jpg': "image/jpeg",
        'jpeg': "image/jpeg",
        'png': "image/png",
        'webp': "image/webp",
        'gif': "image/gif",
    }

    return mime_type_map.get(extension, "application/octet-stream")

@tool("composio_file_processor", "Process downloaded files for AI analysis: text extraction, chunking, and embedding generation.", ComposioFileProcessorParameters)
async def composio_file_processor_tool(**kwargs):
    """
    Async wrapper for the async composio_file_processor function.
    """
    return await composio_file_processor(**kwargs)

async def composio_file_processor(download_response: dict, integration_name: str, filename: str, userid: str, folderid: str = None) -> dict:
    """
    Process a downloaded file for AI analysis: extract text, chunk, and generate embeddings.

    This function handles the AI layer processing only. Storage and persistence operations
    should be handled by the backend service.

    Args:
        download_response: Response from composio download action
        integration_name: Name of the integration (onedrive, googledrive, etc.)
        filename: Name of the file
        userid: User ID
        folderid: Optional folder ID

    Returns:
        Dictionary with extracted text, chunks, embeddings, and processing metadata
    """
    try:
        logger.info(f"Processing file {filename} from {integration_name} for user {userid}")

        # Extract buffer from download_response
        try:
            buffer = extract_buffer(download_response, integration_name)
            buffer_size = len(buffer)
            logger.debug(f"Extracted buffer of size {buffer_size} bytes")
        except ValueError as e:
            raise ValueError(f"Failed to extract file buffer from download response: {str(e)}. Check integration response format.")

        # Check file size limit
        MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
        if buffer_size > MAX_FILE_SIZE:
            raise ValueError(f"File size {buffer_size:,} bytes exceeds maximum limit of {MAX_FILE_SIZE:,} bytes (50MB). Please use smaller files or contact support for larger file processing.")

        # Process file to extract text, chunk, and generate embeddings
        try:
            mime_type = get_mime_type_from_file_name(filename)
            logger.debug(f"Processing file as type: {mime_type}")
            result = process_file_to_chunks_and_embeddings(buffer, filename, mime_type)
            text = result['extracted_text']
            metadata = result['metadata']
            chunks = result['chunks']
            embeddings = result['embeddings']
            logger.info(f"Extracted {len(text)} characters of text")
            logger.info(f"Created {len(chunks)} chunks")
            logger.info(f"Generated embeddings with {len(embeddings)} vectors")
            if len(text) == 0:
                raise ValueError("No text content extracted from file. File may be empty or in an unsupported format.")
            if len(chunks) == 0:
                raise ValueError("Text chunking produced no chunks. Text may be too short.")
            if len(embeddings) != len(chunks):
                raise ValueError(f"Embedding count mismatch: got {len(embeddings)} embeddings for {len(chunks)} chunks")
        except Exception as e:
            raise ValueError(f"File processing failed for {filename}: {str(e)}")

        # Generate file ID for reference
        file_id = str(uuid.uuid4())

        # Return processed data focused on AI results
        return {
            "success": True,
            "fileId": file_id,
            "fileName": filename,
            "fileType": metadata.get("fileType", "unknown"),
            "source": integration_name,
            "text": text,
            "textLength": len(text),
            "chunks": chunks,
            "chunkCount": len(chunks),
            "embeddings": embeddings,
            "embeddingDimension": len(embeddings[0]) if embeddings else 0,
            "metadata": {
                **metadata,
                "integration": integration_name,
                "userid": userid,
                "folderid": folderid,
            },
            "message": f"Successfully processed {filename} from {integration_name}. Extracted {len(text)} characters, created {len(chunks)} searchable chunks with embeddings.",
        }

    except ValueError as e:
        # Validation errors (recoverable)
        return validation_error(str(e), context={
            "integration": integration_name,
            "filename": filename,
            "userid": userid,
            "folderid": folderid
        })
    except Exception as e:
        # Processing errors (non-recoverable)
        return processing_error(
            "file processing",
            str(e),
            context={
                "integration": integration_name,
                "filename": filename,
                "userid": userid,
                "folderid": folderid
            }
        )

def extract_buffer(response: dict, integration_name: str = None) -> bytes:
    """
    Extract file buffer from composio download response.
    Handles different response formats - matches TypeScript implementation exactly.
    """
    # Handle local integration specially
    if integration_name == "local":
        if 'data' in response:
            if isinstance(response['data'], bytes):
                return response['data']
            elif isinstance(response['data'], str):
                return response['data'].encode('utf-8')
        raise ValueError("Local integration requires 'data' field with file content")

    # Check if download was successful 
    if not response.get('successful'):
        raise ValueError(f"Download failed: {response.get('error', 'Unknown error')}")

    response_data = response.get('data', response)

    # Try multiple extraction strategies based on common patterns
    if isinstance(response_data, bytes):
        # Direct buffer
        return response_data
    elif isinstance(response_data, str):
        # Base64 encoded string
        return base64.b64decode(response_data)
    elif isinstance(response_data, dict):
        # Object with various possible structures
        if isinstance(response_data.get('content'), bytes):
            return response_data['content']
        elif isinstance(response_data.get('content'), str):
            # Base64 in content field
            return base64.b64decode(response_data['content'])
        elif isinstance(response_data.get('data'), str):
            # Base64 in nested data field
            return base64.b64decode(response_data['data'])
        elif isinstance(response_data.get('data'), bytes):
            # Buffer in nested data field
            return response_data['data']
        elif 'file' in response_data:
            # Some integrations use 'file' field
            if isinstance(response_data['file'], bytes):
                return response_data['file']
            elif isinstance(response_data['file'], str):
                return base64.b64decode(response_data['file'])
            else:
                raise ValueError(f"Unable to extract file from 'file' field for integration")
        elif 'bytes' in response_data:
            # Some integrations use 'bytes' field
            if isinstance(response_data['bytes'], bytes):
                return response_data['bytes']
            elif isinstance(response_data['bytes'], list):
                return bytes(response_data['bytes'])
            elif isinstance(response_data['bytes'], str):
                return base64.b64decode(response_data['bytes'])
            else:
                raise ValueError(f"Unable to extract file from 'bytes' field for integration")
        elif 's3url' in response_data:
            # Some integrations provide an S3 URL to download from
            if isinstance(response_data['s3url'], str):
                try:
                    resp = requests.get(response_data['s3url'], timeout=30)
                    resp.raise_for_status()
                    return resp.content
                except Exception as e:
                    raise ValueError(f"Unable to download file from S3 URL: {str(e)}")
            else:
                raise ValueError(f"Invalid s3url field type: expected string, got {type(response_data['s3url'])}")
        elif response_data.get('content') and isinstance(response_data['content'], dict) and 's3url' in response_data['content']:
            # Handle nested content object with s3url (e.g., OneDrive)
            if isinstance(response_data['content']['s3url'], str):
                try:
                    resp = requests.get(response_data['content']['s3url'], timeout=30)
                    resp.raise_for_status()
                    return resp.content
                except Exception as e:
                    raise ValueError(f"Unable to download file from S3 URL: {str(e)}")
            else:
                raise ValueError("Invalid nested s3url field type: expected string")
        else:
            # Log the response structure to help debug
            logger.error("Unknown download response structure: %s", json.dumps(response_data, indent=2)[:500])
            raise ValueError(f"Unsupported download response format. Data object keys: {list(response_data.keys())}")
    else:
        raise ValueError(f"Unable to extract file buffer from response. Response type: {type(response_data)}")