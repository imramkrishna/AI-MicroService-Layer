## Microservice Structure

The AI microservice is built using FastAPI and is organized as follows:

- **`config.py`**: Contains configuration settings for the AI models, external APIs, database, and storage.
- **`main.py`**: The entry point of the microservice, which initializes the FastAPI app and includes the routers for different functionalities.
- **`routes/`**: Contains the route handlers for chat, RAG, file processing, and local RAG.
- **`lib/`**: Contains utility functions and libraries for error handling, file processing, and other helper functions.

## Key Files and Their Integration Points

### 1. `config.py`

This file contains the configuration settings for the AI microservice. The backend will need to provide the following environment variables:

- **AI Models**: `google_api_key`, `mistral_api_key`, `ai_model`
- **External APIs**: `composio_api_key`, `composio_mcp_url`, `supermemory_api_key`, `firecrawl_api_key`
- **Database**: `database_url` (This is a placeholder for cache, db is not srtup)
- **Embeddings**: `embedding_dimension`
- **R2 Storage**: `r2_account_id`, `r2_access_key_id`, `r2_secret_access_key`, `r2_bucket`, `s3_url`

### 2. `main.py`

This file initializes the FastAPI app and includes the routers for different functionalities. The backend will interact with the following endpoints:

- **Chat**: `/api/v1/chat`
- **RAG**: `/api/v1/rag-search`
- **File Processing**: `/api/v1/process-file`
- **Batch File Processing**: `/api/v1/process-files`
- **Local RAG**: `/api/v1/local-rag-search`

### 3. `routes/v1/chat.py`

This file handles the chat functionality. The backend will need to:

- **Send User Messages**: Forward user messages to the AI microservice for processing.
- **Receive AI Responses**: Receive the AI-generated responses and stream them back to the frontend.
- **Handle Tool Calls**: Manage tool calls made by the AI, such as searching for files, scraping web pages, or querying databases.

### 4. `routes/v1/rag.py`

This file handles the retrieval-augmented generation functionality. The backend will need to:

- **Query Documents**: Send queries to the AI microservice to search for relevant documents using vector similarity.
- **Receive Context**: Receive the context extracted from the documents and use it to generate responses.

### 5. `routes/v1/process_file.py`

This file handles the file processing functionality. The backend will need to:

- **Upload Files**: Forward files uploaded by the user to the AI microservice for processing.
- **Receive Processed Data**: Receive the processed data, including extracted text, embeddings, and metadata.
- **Store Data**: Store the processed data in the backend database for future use.

### 6. `routes/v1/local_rag.py`

This file handles the local RAG functionality, which is scoped to specific projects or files attached to the current chat. The backend will need to:

- **Query Local Documents**: Send queries to the AI microservice to search for relevant documents within a specific project or file.
- **Receive Local Context**: Receive the context extracted from the local documents and use it to generate responses.

## Integration Flow

### File Upload Flow

1. **User Uploads File**: The user uploads a file through the frontend to the backend.
2. **Backend Processes File**: The backend hashes the file, checks for duplicates, and forwards the file to the AI microservice.
3. **AI Microservice Processes File**: The AI microservice extracts text, generates embeddings, and processes the file.
4. **Backend Stores Data**: The backend receives the processed data and stores it in the database.

### Chat Flow

1. **User Sends Message**: The user sends a message to the backend.
2. **Backend Stores Message**: The backend stores the message in the database and fetches relevant chat history.
3. **Backend Forwards Message**: The backend forwards the message and context to the AI microservice.
4. **AI Microservice Processes Message**: The AI microservice processes the message, calls necessary tools, and generates a response.
5. **Backend Streams Response**: The backend streams the AI-generated response back to the frontend.

## Database and Storage Integration (Important Note!)

**CRITICAL**: The database and R2 storage configurations in the AI microservice are primarily for **caching purposes and future extensibility only**. The current implementation does NOT use them for persistent storage.

### Database Configuration

- The `database_url` in `config.py` is a placeholder for future use
- No ORM or direct database connections exist in the current implementation
- The microservice uses **in-memory caching** with TTL (time-to-live) for performance optimization

### Caching Architecture

The AI microservice implements comprehensive caching:

- **LRU Cache**: Simple in-memory cache with TTL support
  - Embeddings: 5-minute TTL (caches generated embeddings for text)
  - Sessions: 30-minute TTL (caches MCP tool sessions per user+chat)
  - File Processing: 1-hour TTL (caches processed files using SHA-256 content hashing)

- **Session-based Caching**: Per-user+chat isolation for tools and message processing
- **Memory Management**: Uses a session cache manager to isolate cache data between different user sessions

### R2 Storage Configuration

- The R2 storage settings (`r2_account_id`, `r2_access_key_id`, etc.) are **not actively used**
- They serve as placeholders for future cloud storage integration
- File processing handles temporary S3 URLs from composio, but this is not persistent storage

### Backend Responsibilities

Since the AI microservice does not handle persistent storage, the backend must:

- **Store all user data**: Including chat history, processed files, embeddings, and user preferences
- **Provide necessary context**: Send processed chunk data and memory context with each API call
- **Manage file storage**: Handle file uploads, downloads, and retrieval
- **Maintain state**: Keep track of chat sessions and user interactions

The AI microservice focuses on:

- Text extraction and processing
- Embedding generation
- Vector similarity search for RAG
- AI model interactions with tool calling
- In-memory memory management (per session only)

## API Endpoints

### Chat

**Endpoint**: `POST /api/v1/chat`

**Request**:

```json
{
  "messages": [
    {
      "id": "string",
      "role": "string",
      "content": "string",
      "toolCalls": [
        {
          "id": "string",
          "name": "string",
          "args": {},
          "state": "string",
          "result": {}
        }
      ],
      "attachments": [],
      "reasoning": "string"
    }
  ],
  "id": "string",
  "provider": "string",
  "enabledToolkits": [
    {
      "slug": "string",
      "isConnected": true
    }
  ],
  "user_id": "string",
  "tools_config": {},
  "user_preferences": {},
  "user_context": {},
  "rag_context": {},
  "memory_context": [],
  "chunk_data": []
}
```

**Response**:
The response is a streaming response with the following format:

```plaintext
0:{"content":"string"}
2:{"content":"string"}
9:{"toolCallId":"string","toolName":"string","args":{}}
a:{"toolCallId":"string","result":{}}
```

### RAG

**Endpoint**: `POST /api/v1/rag-search`

**Request**:

```json
{
  "query": "string",
  "chunks": [
    {
      "content": "string",
      "embedding": [],
      "metadata": {}
    }
  ],
  "top_k": 5,
  "min_similarity": 0.4
}
```

**Response**:

```json
{
  "success": true,
  "results": [
    {
      "content": "string",
      "similarity": 0.0,
      "metadata": {}
    }
  ],
  "query": "string",
  "total_results": 0,
  "structured_context": "string"
}
```

### File Processing

**Endpoint**: `POST /api/v1/process-file`

**Request**:
The request is a multipart form data with the file to be processed.

**Response**:

```json
{
  "success": true,
  "text": "string",
  "chunks": [],
  "embeddings": [],
  "metadata": {},
  "text_length": 0,
  "chunks_count": 0
}
```

### Batch File Processing

**Endpoint**: `POST /api/v1/process-files`

**Request**:
The request is a multipart form data with multiple files to be processed.

**Response**:

```json
{
  "success": true,
  "results": [
    {
      "success": true,
      "text": "string",
      "chunks": [],
      "embeddings": [],
      "metadata": {},
      "text_length": 0,
      "chunks_count": 0
    }
  ],
  "total_files": 0,
  "total_text_length": 0,
  "total_chunks_count": 0
}
```

### Local RAG

**Endpoint**: `POST /api/v1/local-rag-search`

**Request**:

```json
{
  "query": "string",
  "chunks": [
    {
      "content": "string",
      "embedding": [],
      "metadata": {}
    }
  ],
  "project_ids": [],
  "file_ids": [],
  "top_k": 5,
  "min_similarity": 0.4
}
```

**Response**:

```json
{
  "success": true,
  "results": [
    {
      "content": "string",
      "similarity": 0.0,
      "metadata": {}
    }
  ],
  "query": "string",
  "total_results": 0
}
```

## Tool Calling Architecture

The AI microservice supports tool calling with the following categories of tools:

### Memory Tools

- **`search_memories`**: Search for relevant memories in the provided conversation history
- **`add_memory`**: Add a new memory to the provided memory store for future reference

### RAG Tools

- **`global_rag_search`**: Global RAG search across all user's documents using vector similarity
- **`local_rag_search`**: Local RAG search within specific files or projects

### File Tools

- **`composio_file_processor`**: Process downloaded files for AI analysis (text extraction, chunking, embedding generation)
- **`smart_file_reader`**: Process and analyze files from cloud storage integrations

### Web Tools

- **`firecrawl`**: Scrape web pages and extract information
- **`firesearch`**: Search the web using Firecrawl's search API

### Composio Tools

Dynamic MCP tools from various integrations

## Model Configuration

The AI microservice supports multiple AI models with fallback behavior:

### Cache Types

1. **Session Cache**: Per-user+chat MCP tool sessions (30-minute TTL)
2. **Message Processing Cache**: Processed messages and prompts (cached per user)
3. **Tool Call Cache**: Tool call results within a single chat session
4. **Embedding Cache**: Generated embeddings (5-minute TTL)
5. **File Processing Cache**: Processed files using SHA-256 content hashing (1-hour TTL)

### Cache Keys

- User+Chat specific: `{user_id}-{chat_id}-...`
- User specific: `{user_id}-...`
- Global: General purpose cache keys

## System Prompt Customization

The system prompt is dynamically built based on user preferences, context, and available tools:

### Primary Context

- User's custom system preferences from `user_preferences.systempreferences.customsystemprompt`

### User Context

- File count and recent files
- Chat count and recent chat titles

### Available Tools

Dynamic list of tool descriptions based on actually available tools
# AiMicroServiceLayer
