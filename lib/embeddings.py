import google.genai as genai
from mistralai import Mistral
import os
import sys
from config import GOOGLE_API_KEY, MISTRAL_API_KEY, AI_MODEL, EMBEDDING_DIMENSION, GEMINI_EMBEDDING_MODEL, MISTRAL_EMBEDDING_MODEL
import logging
from abc import ABC, abstractmethod

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

logger = logging.getLogger(__name__)

# Initialize clients
gemini_client = genai.Client(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None
mistral_client = Mistral(api_key=MISTRAL_API_KEY) if MISTRAL_API_KEY else None

class EmbeddingsProvider(ABC):
    """Abstract base class for embeddings providers."""

    @abstractmethod
    def embed(self, text, options=None):
        """Generate embedding for a single text."""
        pass

    @abstractmethod
    def embedMany(self, texts, options=None):
        """Generate embeddings for multiple texts."""
        pass

class GoogleEmbeddingsProvider(EmbeddingsProvider):
    def __init__(self, client):
        self.client = client

    def embed(self, text, options=None):
        options = options or {}
        task_type = options.get('taskType', 'retrieval_document')
        output_dimensionality = options.get('outputDimensionality', EMBEDDING_DIMENSION)
        result = self.client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=text,
            config={"task_type": task_type, "output_dimensionality": output_dimensionality}
        )
        return result.embeddings[0].values[:EMBEDDING_DIMENSION]

    def embedMany(self, texts, options=None):
        options = options or {}
        task_type = options.get('taskType', 'retrieval_document')
        output_dimensionality = options.get('outputDimensionality', EMBEDDING_DIMENSION)
        result = self.client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=texts,
            config={"task_type": task_type, "output_dimensionality": output_dimensionality}
        )
        return [e.values[:EMBEDDING_DIMENSION] for e in result.embeddings]

class MistralEmbeddingsProvider(EmbeddingsProvider):
    def __init__(self, client):
        self.client = client

    def embed(self, text, options=None):
        options = options or {}
        response = self.client.embeddings.create(
            model=MISTRAL_EMBEDDING_MODEL,
            inputs=[text]
        )
        return response.data[0].embedding[:EMBEDDING_DIMENSION]

    def embedMany(self, texts, options=None):
        options = options or {}
        response = self.client.embeddings.create(
            model=MISTRAL_EMBEDDING_MODEL,
            inputs=texts
        )
        return [embedding.embedding[:EMBEDDING_DIMENSION] for embedding in response.data]

# Initialize providers
providers = {
    "gemini": GoogleEmbeddingsProvider(gemini_client) if gemini_client else None,
    "mistral": MistralEmbeddingsProvider(mistral_client) if mistral_client else None
}

def generate_embeddings(chunks, model=None, options=None):
    """
    Generate embeddings for a list of text chunks

    Args:
        chunks: List of text chunks to embed (dicts with 'content' or strings)
        model: Model to use ('gemini' or 'mistral'), defaults to config
        options: Provider-specific options (e.g., taskType, outputDimensionality)

    Returns:
        List of embedding vectors
    """
    model = model or AI_MODEL
    options = options or {}

    # Extract text content from chunks
    texts = [chunk['content'] if isinstance(chunk, dict) else chunk for chunk in chunks]

    # Generate embeddings if not cached
    if model == "mistral" and providers["mistral"]:
        try:
            result = providers["mistral"].embedMany(texts, options)
            return result
        except Exception as e:
            logger.warning(f"Mistral embeddings failed: {e}, falling back to Gemini")
            if providers["gemini"]:
                result = providers["gemini"].embedMany(texts, options)
                return result

    if providers["gemini"]:
        try:
            result = providers["gemini"].embedMany(texts, options)
            return result
        except Exception as e:
            logger.warning(f"Gemini embeddings failed: {e}, falling back to Mistral")
            if providers["mistral"]:
                result = providers["mistral"].embedMany(texts, options)
                return result

    raise Exception("No embedding provider available")

def generate_embedding(query, model=None, options=None):
    """
    Generate embedding for a single query

    Args:
        query: Text to embed
        model: Model to use ('gemini' or 'mistral'), defaults to config
        options: Provider-specific options (e.g., taskType, outputDimensionality)

    Returns:
        Embedding vector
    """
    embeddings = generate_embeddings([query], model, options)
    return embeddings[0] if embeddings else []

# Legacy function aliases for backward compatibility
def generateembeddings(chunks):
    return generate_embeddings(chunks)

def generateembedding(query):
    return generate_embedding(query)