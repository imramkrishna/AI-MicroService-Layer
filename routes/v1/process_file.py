from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import io
from lib.file_processing import process_file, process_file_to_chunks_and_embeddings
from lib.error_utils import ValidationError, ProcessingError, create_error_response
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

class ProcessFileResponse(BaseModel):
    success: bool
    text: str
    chunks: List[str]
    embeddings: List[List[float]]
    metadata: Dict[str, Any]
    text_length: int
    chunks_count: int

class BatchProcessFileResponse(BaseModel):
    success: bool
    results: List[ProcessFileResponse]
    total_files: int
    total_text_length: int
    total_chunks_count: int

@router.post("/process-file", response_model=ProcessFileResponse)
async def process_file_endpoint(file: UploadFile = File(...)):
    """
    Process a file: extract text, chunk it, and generate embeddings.

    Receives file data from backend, processes it using AI components,
    and returns structured results.
    """
    try:
        # Validate input
        if not file:
            raise ValidationError("File cannot be empty", field="file")

        if not file.filename:
            raise ValidationError("File name cannot be empty", field="file_name")

        # Read file content
        file_bytes = await file.read()
        logger.info(f"Processing file: {file.filename} ({len(file_bytes)} bytes)")

        # Process file to extract text, chunk, and generate embeddings
        result = process_file_to_chunks_and_embeddings(file_bytes, file.filename, file.content_type)

        logger.info(f"Extracted {result['text_length']} characters of text")
        logger.info(f"Created {result['chunks_count']} text chunks")
        logger.info(f"Generated {len(result['embeddings'])} embeddings")

        return ProcessFileResponse(
            success=True,
            text=result['extracted_text'],
            chunks=[chunk['content'] for chunk in result['chunks']],
            embeddings=result['embeddings'],
            metadata=result['metadata'],
            text_length=result['text_length'],
            chunks_count=result['chunks_count']
        )

    except ValidationError as e:
        logger.error(f"File processing validation error: {e}")
        raise HTTPException(status_code=400, detail=e.to_error_response())
    except ProcessingError as e:
        logger.error(f"File processing error: {e}")
        raise HTTPException(status_code=500, detail=e.to_error_response())
    except Exception as e:
        logger.error(f"Unexpected error in file processing: {e}")
        error = ProcessingError("file processing", details=str(e))
        raise HTTPException(status_code=500, detail=error.to_error_response())

@router.post("/process-files", response_model=BatchProcessFileResponse)
async def process_files_endpoint(files: List[UploadFile] = File(...)):
    """
    Process multiple files in batch: extract text, chunk it, and generate embeddings.

    Receives multiple file data from backend, processes them using AI components,
    and returns structured results for each file.
    """
    try:
        if not files:
            raise ValidationError("Files list cannot be empty", field="files")

        results = []
        total_text_length = 0
        total_chunks_count = 0

        for file in files:
            # Validate individual file
            if not file:
                raise ValidationError("File cannot be empty", field="file")

            if not file.filename:
                raise ValidationError("File name cannot be empty", field="file_name")

            # Read file content
            file_bytes = await file.read()
            logger.info(f"Processing file: {file.filename} ({len(file_bytes)} bytes)")

            # Process file to extract text, chunk, and generate embeddings
            result = process_file_to_chunks_and_embeddings(file_bytes, file.filename, file.content_type)

            logger.info(f"Extracted {result['text_length']} characters of text from {file.filename}")
            logger.info(f"Created {result['chunks_count']} text chunks for {file.filename}")
            logger.info(f"Generated {len(result['embeddings'])} embeddings for {file.filename}")

            # Update totals
            total_text_length += result['text_length']
            total_chunks_count += result['chunks_count']

            # Add to results
            results.append(ProcessFileResponse(
                success=True,
                text=result['extracted_text'],
                chunks=[chunk['content'] for chunk in result['chunks']],
                embeddings=result['embeddings'],
                metadata=result['metadata'],
                text_length=result['text_length'],
                chunks_count=result['chunks_count']
            ))

        return BatchProcessFileResponse(
            success=True,
            results=results,
            total_files=len(files),
            total_text_length=total_text_length,
            total_chunks_count=total_chunks_count
        )

    except ValidationError as e:
        logger.error(f"Batch file processing validation error: {e}")
        raise HTTPException(status_code=400, detail=e.to_error_response())
    except ProcessingError as e:
        logger.error(f"Batch file processing error: {e}")
        raise HTTPException(status_code=500, detail=e.to_error_response())
    except Exception as e:
        logger.error(f"Unexpected error in batch file processing: {e}")
        error = ProcessingError("batch file processing", details=str(e))
        raise HTTPException(status_code=500, detail=error.to_error_response())