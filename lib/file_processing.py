import mammoth
import openpyxl
import io
import base64
import json
import os
import sys
import csv
import logging
from datetime import datetime
from ai.model import call_model
from config import GEMINI_FLASH_LITE_25_MODEL
from lib.error_utils import ProcessingError

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

logger = logging.getLogger(__name__)

# Type definitions
class ProcessedDocument:
    def __init__(self, text, metadata, data=None):
        self.text = text
        self.metadata = metadata
        self.data = data

class CSVMetadata:
    def __init__(self, headers, row_count, column_mappings):
        self.headers = headers
        self.row_count = row_count
        self.column_mappings = column_mappings

# MIME type mappings
EXTENSION_MIME_MAP = {
    'pdf': ["application/pdf"],
    'docx': ["application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
    'pptx': ["application/vnd.openxmlformats-officedocument.presentationml.presentation"],
    'xlsx': ["application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"],
    'xls': ["application/vnd.ms-excel"],
    'csv': ["text/csv", "application/csv"],
    'txt': ["text/plain"],
    'md': ["text/markdown", "text/plain"],
    'jpg': ["image/jpeg"],
    'jpeg': ["image/jpeg"],
    'png': ["image/png"],
    'webp': ["image/webp"],
    'gif': ["image/gif"],
}

def get_file_category(file_name):
    extension = file_name.split('.')[-1].lower()
    category_map = {
        'pdf': "PDF Document",
        'docx': "Word Document",
        'pptx': "PowerPoint Presentation",
        'xlsx': "Excel Spreadsheet",
        'xls': "Excel Spreadsheet",
        'csv': "CSV Data",
        'txt': "Plain Text",
        'md': "Markdown Document",
        'jpg': "JPEG Image",
        'jpeg': "JPEG Image",
        'png': "PNG Image",
        'webp': "WEBP Image",
        'gif': "GIF Image",
    }
    return category_map.get(extension, "Unknown")

def validate_file_size(buffer, file_name):
    """Validate file size and warn for large files."""
    size_mb = len(buffer) / (1024 * 1024)
    if size_mb > 50:
        logger.warning(f"Large file detected: {file_name} ({size_mb:.2f} MB). Processing may consume significant memory.")
    return size_mb

def get_file_cache_key(buffer, file_name, mime_type):
    """Generate a cache key for file processing based on file content and metadata"""
    import hashlib
    
    # Create a hash of the buffer content
    content_hash = hashlib.sha256(buffer).hexdigest()
    
    # Include file name and mime type in the key
    key = f"file_processing:{content_hash}:{file_name}:{mime_type}"
    return key

def process_file(buffer, file_name, mime_type):
    # Validate file size
    validate_file_size(buffer, file_name)

    extension = file_name.split('.')[-1].lower()
    canonical = resolve_file_type(extension, mime_type)

    if canonical == 'pdf':
        return process_pdf(buffer)
    elif canonical in ['jpg', 'jpeg', 'png', 'webp', 'gif']:
        return process_image(buffer, canonical)
    elif canonical == 'docx':
        return process_docx(buffer)
    elif canonical == 'pptx':
        return process_pptx(buffer)
    elif canonical in ['xlsx', 'xls']:
        return process_excel(buffer)
    elif canonical == 'csv':
        return process_csv(buffer)
    elif canonical in ['txt', 'md']:
        return process_plain_text(buffer, canonical)
    else:
        raise ProcessingError("file type validation", f"Unsupported file type: {extension}")

def process_pdf(buffer):
    try:
        size_mb = len(buffer) / (1024 * 1024)
        if size_mb > 100:  # Warn for very large PDFs
            logger.warning(f"Processing large PDF ({size_mb:.2f} MB). This may consume significant memory and time.")

        from ai.model import gemini_client
        text = perform_ocr_with_gemini(buffer, "application/pdf", gemini_client)
        return ProcessedDocument(
            text,
            {
                "fileType": "pdf",
                "processedAt": datetime.now().isoformat(),
                "originalFormat": "pdf",
                "hasOCR": True,
            }
        )
    except Exception as error:
        #raise ValueError(f"Failed to process PDF: {str(error)}")
        logger.error(f"PDF processing failed: {error}")
        raise ProcessingError("PDF processing", details=str(error)) from error

def process_image(buffer, format):
    try:
        size_mb = len(buffer) / (1024 * 1024)
        if size_mb > 10:  # Images larger than 10MB may be problematic
            logger.warning(f"Processing large image ({size_mb:.2f} MB). OCR may fail or be slow.")

        from ai.model import gemini_client
        mime_map = {
            'jpg': "image/jpeg",
            'jpeg': "image/jpeg",
            'png': "image/png",
            'webp': "image/webp",
            'gif': "image/gif",
        }
        mime_type = mime_map.get(format, "image/jpeg")
        text = perform_ocr_with_gemini(buffer, mime_type, gemini_client)
        return ProcessedDocument(
            text,
            {
                "fileType": format,
                "processedAt": datetime.now().isoformat(),
                "originalFormat": format,
                "hasOCR": True,
            }
        )
    except Exception as error:
        logger.error(f"Image processing failed: {error}")
        raise ProcessingError(f"Image processing ({format})", details=str(error)) from error

def process_docx(buffer):
    try:
        result = mammoth.extract_raw_text(io.BytesIO(buffer))
        text = result.value.strip()

        if not text:
            raise ValueError("No text extracted from DOCX")

        return ProcessedDocument(
            text,
            {
                "fileType": "docx",
                "processedAt": datetime.now().isoformat(),
                "originalFormat": "docx",
            }
        )
    except Exception as error:
        logger.error(f"DOCX processing failed: {error}")
        raise ProcessingError("DOCX processing", details=str(error)) from error

def process_pptx(buffer):
    try:
        # Use python-pptx library for robust PPTX parsing
        from pptx import Presentation

        presentation = Presentation(io.BytesIO(buffer))
        extracted_text = ""

        for slide in presentation.slides:
            slide_text = ""
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    slide_text += shape.text + " "
            extracted_text += f"{slide_text.strip()}\n\n"

        if not extracted_text.strip():
            raise ValueError("No text extracted from PPTX")

        return ProcessedDocument(
            extracted_text.strip(),
            {
                "fileType": "pptx",
                "processedAt": datetime.now().isoformat(),
                "originalFormat": "pptx",
                "pageCount": len(presentation.slides),
            }
        )
    except Exception as error:
        logger.error(f"PPTX processing failed: {error}")
        raise ProcessingError("PPTX processing", details=str(error)) from error

def process_excel(buffer):
    try:
        # Use openpyxl for both .xlsx and .xls files
        wb = openpyxl.load_workbook(io.BytesIO(buffer))

        sheets_data = {}
        sheet_names = []

        for sheet in wb:
            sheet_name = sheet.title
            sheet_names.append(sheet_name)

            # Get all rows
            rows = list(sheet.iter_rows(values_only=True))
            if not rows:
                sheets_data[sheet_name] = {'headers': [], 'rows': []}
                continue

            # Assume first row is headers
            headers = [str(cell) if cell is not None else '' for cell in rows[0]]
            data_rows = rows[1:]

            # Convert rows to dicts
            row_dicts = []
            for row in data_rows:
                row_dict = {}
                for i, cell in enumerate(row):
                    if i < len(headers):
                        row_dict[headers[i]] = str(cell) if cell is not None else ''
                row_dicts.append(row_dict)

            sheets_data[sheet_name] = {'headers': headers, 'rows': row_dicts}

        # Structured data
        structured_data = {'sheets': sheets_data}

        # For backward compatibility, create concatenated text
        all_text = ""
        for sheet_name, sheet_info in sheets_data.items():
            all_text += f"\n\n=== Sheet: {sheet_name} ===\n\n"
            if sheet_info['headers']:
                all_text += ' | '.join(sheet_info['headers']) + '\n'
                all_text += '-' * len(' | '.join(sheet_info['headers'])) + '\n'
            for row in sheet_info['rows']:
                all_text += ' | '.join(str(row.get(h, '')) for h in sheet_info['headers']) + '\n'

        return ProcessedDocument(
            all_text.strip(),
            {
                "fileType": "excel",
                "processedAt": datetime.now().isoformat(),
                "originalFormat": "xlsx",
                "sheetNames": sheet_names,
                "sheetCount": len(sheet_names),
                "structured": True,
            },
            data=structured_data
        )
    except Exception as error:
        logger.error(f"EXCEL processing failed: {error}")
        raise ProcessingError("EXCEL processing", details=str(error)) from error

def process_csv(buffer):
    try:
        csv_text = buffer.decode('utf-8')
        return process_csv_data_streaming(csv_text)
    except Exception as error:
        logger.error(f"CSV processing failed: {error}")
        raise ProcessingError("CSV processing", details=str(error)) from error

def process_csv_data_streaming(csv_text):
    """Process CSV data using streaming approach for large files"""
    # Use csv.reader for streaming
    reader = csv.reader(io.StringIO(csv_text))
    headers = next(reader)  # Read headers

    # Use LLM to generate intelligent column mappings
    column_mappings = generate_column_mappings(headers)

    # Prepare rows data, processing in batches to avoid memory issues
    rows_data = []
    batch_size = 1000  # Process in batches
    row_count = 0

    for row in reader:
        row_count += 1
        row_data = {}
        for i, value in enumerate(row):
            if i < len(headers):
                header = headers[i]
                if value and str(value).strip():
                    mapped_key = column_mappings.get(header, header.lower())
                    row_data[mapped_key] = str(value).strip()
        if row_data:
            rows_data.append(row_data)

        # Process in batches if too many rows
        if len(rows_data) >= batch_size:
            # For now, continue accumulating, but in future could process batches
            pass

    # Use LLM to convert rows to natural language sentences in batch
    sentences = convert_row_to_sentence(headers, rows_data, column_mappings)

    return ProcessedDocument(
        '\n'.join(sentences),
        {
            "fileType": "csv",
            "processedAt": datetime.now().isoformat(),
            "originalFormat": "csv",
            "csvMetadata": CSVMetadata(headers, row_count, column_mappings).__dict__,
        }
    )

def generate_column_mappings(headers):
    """Use LLM to generate intelligent column mappings for CSV data with sophisticated fallback logic"""
    headers_str = ', '.join(headers)

    logger.info(f"Starting AI-powered column mapping generation for {len(headers)} headers: {headers_str}")

    # Primary prompt - detailed analysis
    primary_prompt = f"""
    You are an expert data analyst. Analyze these CSV column headers and create intelligent semantic mappings.

    TASK: Map each header to its semantic meaning or normalized name.

    INPUT HEADERS: {headers_str}

    INSTRUCTIONS:
    1. Identify the semantic category for each header (e.g., name, date, contact, financial, category)
    2. Normalize names using snake_case (lowercase with underscores)
    3. Group similar concepts together
    4. Handle variations intelligently

    COMMON PATTERNS:
    - Personal: first_name, fname, firstName, given_name -> first_name
    - Personal: last_name, lname, surname -> last_name
    - Dates: date, created_at, timestamp, birth_date -> date
    - Contact: email, email_address, e_mail -> email
    - Contact: phone, phone_number, mobile -> phone
    - Financial: price, cost, amount, value -> amount
    - Categories: type, category, kind, class -> category
    - IDs: id, identifier, key -> id

    OUTPUT FORMAT: Return ONLY a valid JSON object with original headers as keys and normalized semantic names as values.
    Example: {{"Name": "name", "Email Address": "email", "Phone #": "phone"}}

    Do not include any explanation, comments, or additional text. Only JSON.
    """

    # Secondary prompt - simpler, more direct
    secondary_prompt = f"""
    Map these CSV headers to normalized names. Return JSON only.

    Headers: {headers_str}

    Rules:
    - Use lowercase with underscores
    - Group similar concepts
    - Examples: "First Name" -> "first_name", "Email Address" -> "email"

    JSON format: {{"original": "normalized", ...}}
    """

    # Attempt 1: Primary prompt
    try:
        response_text = call_model(primary_prompt, model="gemini", options={"temperature": 0.1})
        mappings = json.loads(response_text.strip())
        if isinstance(mappings, dict) and mappings:
            return mappings
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        pass  # Fall through to next attempt

    # Attempt 2: Secondary prompt with different model/temperature
    try:
        response_text = call_model(secondary_prompt, model="gemini", options={"temperature": 0.0})
        mappings = json.loads(response_text.strip())
        if isinstance(mappings, dict) and mappings:
            return mappings
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        pass  # Fall through to fallback

    # Attempt 3: Try Mistral if available
    try:
        response_text = call_model(primary_prompt, model="mistral", options={"temperature": 0.1})
        mappings = json.loads(response_text.strip())
        if isinstance(mappings, dict) and mappings:
            return mappings
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        pass  # Fall through to final fallback

    # Final fallback: Rule-based mapping
    return {header: header.lower().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '').replace('[', '').replace(']', '') for header in headers}

def convert_row_to_sentence(headers, rows_data, column_mappings):
    """Use LLM to convert CSV rows to natural language sentences in batch"""
    if not rows_data:
        return []

    # Prepare prompt for batch processing
    data_str = json.dumps(rows_data, indent=2)

    prompt = f"""
    You are a skilled writer. Convert each of these structured data records into a single, coherent natural language sentence.

    TASK: Create flowing, readable sentences that summarize the key information from each data record.

    DATA RECORDS: {data_str}

    GUIDELINES:
    1. Write one complete sentence per record
    2. Use natural, conversational language
    3. Prioritize the most important/unique information
    4. Connect related fields logically (e.g., person + location, product + price)
    5. Avoid listing all fields mechanically - synthesize into a narrative
    6. Handle missing or empty values gracefully

    EXAMPLES:
    - {{"first_name": "John", "last_name": "Doe", "age": "30", "city": "New York"}} -> "John Doe is a 30-year-old resident of New York."
    - {{"product": "Laptop", "price": "$999", "brand": "Dell", "category": "Electronics"}} -> "The Dell Laptop, an electronics product, is priced at $999."
    - {{"company": "TechCorp", "employees": "500", "industry": "Software"}} -> "TechCorp is a software company with 500 employees."

    OUTPUT: Return ONLY a JSON array of sentences, one for each record. No additional text, comments, or formatting.
    Example: ["Sentence 1.", "Sentence 2."]
    """

    try:
        response_text = call_model(prompt, model="gemini", options={"temperature": 0.3})
        sentences = json.loads(response_text.strip())
        if isinstance(sentences, list) and len(sentences) == len(rows_data):
            return sentences
    except Exception as e:
        pass  # Fall through to basic fallback

    # Basic fallback: Simple concatenation for each row
    sentences = []
    for row_data in rows_data:
        values = [str(v) for v in row_data.values() if v.strip()]
        sentence = ' '.join(values) if values else ''
        sentences.append(sentence)
    return sentences

def process_plain_text(buffer, extension):
    # Read text in chunks to handle large files
    text = ""
    chunk_size = 1024 * 1024  # 1MB chunks
    with io.BytesIO(buffer) as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            text += chunk.decode('utf-8')

    text = text.strip()

    if not text:
        raise ProcessingError("plain text processing", "Empty text file")

    return ProcessedDocument(
        text,
        {
            "fileType": extension,
            "processedAt": datetime.now().isoformat(),
            "originalFormat": extension,
        }
    )

def perform_ocr_with_gemini(buffer, mime_type, gemini_client=None):
    try:
        base64_data = base64.b64encode(buffer).decode('utf-8')
        #data_url = f"data:{mime_type};base64,{base64_data}"

        # Use the provided client or create a new one if not available
        if gemini_client is None:
            import google.genai as genai
            from config import GOOGLE_API_KEY
            gemini_client = genai.Client(api_key=GOOGLE_API_KEY)

        response = gemini_client.models.generate_content(
            model=GEMINI_FLASH_LITE_25_MODEL,  # Correct model for file processing
            contents=[
                {
                    "parts": [
                        {"text": "Extract all text from this document. Return only the extracted text, no additional comments."},
                        {"inline_data": {"mime_type": mime_type, "data": base64_data}}
                    ]
                }
            ]
        )

        return response.text
    except Exception as error:
        logger.error(f"OCR with Gemini failed: {error}")
        raise ProcessingError("OCR with Gemini", details=str(error)) from error

def is_valid_file_type(file_name):
    extension = file_name.split('.')[-1].lower()
    valid_extensions = [
        "pdf", "docx", "pptx", "xlsx", "xls", "csv", "txt", "md",
        "jpg", "jpeg", "png", "webp", "gif"
    ]
    return extension in valid_extensions

def resolve_file_type(ext, mime_type):
    lower_mime = (mime_type or "").lower()

    # Direct match
    if ext and ext in EXTENSION_MIME_MAP:
        allowed = EXTENSION_MIME_MAP[ext]
        if allowed and lower_mime not in allowed:
            # Try to find another extension
            inferred = next((k for k, v in EXTENSION_MIME_MAP.items() if lower_mime in v), None)
            if inferred:
                return inferred
            raise ValueError(f"MIME type '{lower_mime}' not valid for extension '.{ext}'")
        return ext

    # Infer from mime
    inferred = next((k for k, v in EXTENSION_MIME_MAP.items() if lower_mime in v), None)
    if inferred:
        return inferred

    raise ValueError(f"Unsupported file: extension='{ext or '<none>'}', mime='{lower_mime}'")

def process_file_to_chunks_and_embeddings(file_content, file_name, file_type, extracted_text=None, metadata=None):
    """
    Process file content to extract text (if needed), chunk it, and generate embeddings.

    Args:
        file_content: Raw file content as bytes
        file_name: Original file name
        file_type: MIME type
        extracted_text: Pre-extracted text (optional, will extract if not provided)
        metadata: Pre-extracted metadata (optional, will extract if not provided)

    Returns:
        dict: Processing results with extracted text, chunks, embeddings, and metadata

    Raises:
        ProcessingError: If processing fails
    """
    from lib.chunking import chunk_text
    from lib.embeddings import generate_embeddings
    from lib.error_utils import ProcessingError, EmbeddingError
    import logging

    logger = logging.getLogger(__name__)

    try:
        # Extract text and metadata if not provided
        if extracted_text is None or metadata is None:
            logger.info(f"Extracting text from {file_name}...")
            processed = process_file(file_content, file_name, file_type)
            extracted_text = processed.text
            metadata = processed.metadata

        if not extracted_text or not extracted_text.strip():
            raise ProcessingError("text extraction", "No text content found in file")

        # Chunk the text
        logger.info(f"Chunking text for {file_name}...")
        chunks = chunk_text(extracted_text)

        if not chunks:
            raise ProcessingError("chunking", "Failed to create text chunks")

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        try:
            embeddings = generate_embeddings(chunks)
            if len(embeddings) != len(chunks):
                raise EmbeddingError("embedding generation", "dimension mismatch", dimension_mismatch=True)
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise EmbeddingError("embedding service", "generation failed", details=str(e))

        logger.info(f"Successfully processed file: {len(chunks)} chunks generated")

        return {
            "extracted_text": extracted_text,
            "chunks": chunks,
            "embeddings": embeddings,
            "metadata": metadata,
            "chunks_count": len(chunks),
            "text_length": len(extracted_text)
        }

    except ProcessingError:
        raise
    except EmbeddingError:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in file processing: {e}")
        raise ProcessingError("file processing", "unexpected error", details=str(e))

def process_file_pipeline(file_id, file_content, file_name, file_type, user_id, folder_id=None, extracted_text=None):
    """
    Complete file processing pipeline: text extraction, chunking, and embedding generation.

    Args:
        file_id: Unique file identifier
        file_content: Raw file content as bytes
        file_name: Original file name
        file_type: MIME type
        user_id: User ID
        folder_id: Optional folder/project ID
        extracted_text: Pre-extracted text (optional, will extract if not provided)

    Returns:
        dict: Processing results with extracted text, chunks, embeddings, and metadata

    Raises:
        ProcessingError: If processing fails
    """
    from lib.error_utils import ProcessingError
    import logging

    logger = logging.getLogger(__name__)

    try:
        # Use the common processing function
        result = process_file_to_chunks_and_embeddings(file_content, file_name, file_type, extracted_text)

        logger.info(f"Successfully processed file {file_id}: {result['chunks_count']} chunks generated")

        # Prepare chunk data with metadata
        chunk_data = []
        for i, (chunk, embedding) in enumerate(zip(result['chunks'], result['embeddings'])):
            chunk_data.append({
                "content": chunk['content'],
                "embedding": embedding,
                "metadata": {
                    "page_number": 1,
                    "chunk_index": i,
                    "file_id": file_id,
                    "user_id": user_id,
                    "folder_id": folder_id
                }
            })

        return {
            "extracted_text": result['extracted_text'],
            "chunks": chunk_data,
            "chunks_count": result['chunks_count'],
            "text_length": result['text_length'],
            "processing_completed_at": datetime.now().isoformat()
        }

    except ProcessingError:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in file processing pipeline: {e}")
        raise ProcessingError("file processing pipeline", "unexpected error", details=str(e))