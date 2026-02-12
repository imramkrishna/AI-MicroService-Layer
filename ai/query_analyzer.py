import hashlib
from typing import Dict, List, Any, Optional
from collections import OrderedDict
import time
import json
import logging
from ai.model import call_model
from config import GEMINI_FLASH_LITE_MODEL

logger = logging.getLogger(__name__)


class QueryAnalyzer:
    """ML-based query classifier using Gemini Flash for fast, accurate classification"""
    
    @staticmethod
    def analyze_query(message: str, has_attachments: bool = False) -> Dict[str, Any]:
        """
        Analyze query using Gemini Flash classifier
        
        Args:
            message: User query string
            has_attachments: Whether query has file attachments
            
        Returns:
            Structured classification result
        """
        prompt = QueryAnalyzer._build_classification_prompt(message, has_attachments)
        
        try:
            response, usage = call_model(
                prompt=prompt,
                model=GEMINI_FLASH_LITE_MODEL,
                options={"temperature": 0.1}
            )
            
            # Parse JSON response with improved robustness
            try:
                # Extract JSON from response (handle cases where LLM adds extra text)
                response_clean = response.strip()
                # Find JSON object boundaries
                if '{' in response_clean and '}' in response_clean:
                    json_start = response_clean.index('{')
                    json_end = response_clean.rindex('}') + 1
                    response_clean = response_clean[json_start:json_end]
                
                result = json.loads(response_clean)
            except json.JSONDecodeError as e:
                logger.error(f"JSON parsing failed for query analysis: {e} - Response: {response}")
                # Fallback to safe defaults if parsing fails
                result = QueryAnalyzer._get_safe_defaults()
            
            # Ensure all fields are present
            result = QueryAnalyzer._ensure_complete_result(result)
            
            # Add token usage to result
            if usage:
                result.update({
                    'input_tokens': usage['input_tokens'],
                    'output_tokens': usage['output_tokens'],
                    'total_tokens': usage['total_tokens']
                })
            
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing query: {e}")
            return QueryAnalyzer._get_safe_defaults()
    
    @staticmethod
    def _build_classification_prompt(message: str, has_attachments: bool) -> str:
        """Build classification prompt for LLM"""
        attachments_info = "with file attachments" if has_attachments else "without file attachments"
        
        return f"""You are an expert AI query classifier. Analyze the following user query {attachments_info} and determine the required capabilities.

User Query:
{message}

Return ONLY valid JSON with these EXACT fields:
- needs_files: bool (needs file access/processing)
- needs_rag: bool (needs RAG/knowledge base retrieval)
- needs_integrations: bool (needs external tool integration)
- needs_web: bool (needs web search/browsing)
- is_simple_qa: bool (is simple factual question without complex context)
- memory_limit: int (max messages to include from history, 0-20)
- prompt_segments: list (identified question types e.g. ["technical", "code", "general"])
- confidence: float (0.0-1.0 confidence in classification)
- reasoning: str (brief explanation of classification)

Be precise:
- needs_files: True if mentions files, uploads, or document processing
- needs_rag: True if asks about specific knowledge base content
- needs_integrations: True if asks to use tools or external services
- needs_web: True if asks for current info or web-based data
- is_simple_qa: True only if question can be answered with basic facts

Example response:
{{
  "needs_files": false,
  "needs_rag": true,
  "needs_integrations": false,
  "needs_web": false,
  "is_simple_qa": false,
  "memory_limit": 0,
  "prompt_segments": ["technical", "code"],
  "confidence": 0.95,
  "reasoning": "Query asks about specific code implementation in knowledge base"
}}"""
    
    @staticmethod
    def _get_safe_defaults() -> Dict[str, Any]:
        """Return safe default classification if analysis fails"""
        return {
            "needs_files": False,
            "needs_rag": False,
            "needs_integrations": False,
            "needs_web": False,
            "is_simple_qa": False,
            "memory_limit": 0,
            "prompt_segments": ["general"],
            "confidence": 0.5,
            "reasoning": "Analysis failed, using default classification"
        }
    
    @staticmethod
    def _ensure_complete_result(result: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure all required fields are present with valid values"""
        defaults = QueryAnalyzer._get_safe_defaults()
        
        for field, default_value in defaults.items():
            if field not in result:
                result[field] = default_value
        
        # Validate numeric ranges
        result["memory_limit"] = max(0, min(20, result.get("memory_limit", 0)))
        result["confidence"] = max(0.0, min(1.0, result.get("confidence", 0.5)))
        
        # Validate lists
        if not isinstance(result.get("prompt_segments"), list):
            result["prompt_segments"] = ["general"]
        
        # Validate booleans
        for bool_field in ["needs_files", "needs_rag", 
                        "needs_integrations", "needs_web", "is_simple_qa"]:
            if not isinstance(result.get(bool_field), bool):
                result[bool_field] = False
        
        return result


class QueryClassifierCache:
    """LRU cache for query classifier results with monitoring"""
    
    def __init__(self, max_size: int = 1000):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.stats = {
            "hits": 0,
            "misses": 0,
            "total_requests": 0,
            "hit_rate": 0.0
        }
    
    @staticmethod
    def _generate_cache_key(message: str, has_attachments: bool) -> str:
        """Generate unique cache key: hash(message):has_attachments"""
        message_hash = hashlib.md5(message.encode('utf-8')).hexdigest()
        return f"{message_hash}:{str(has_attachments).lower()}"
    
    def get(self, message: str, has_attachments: bool) -> Optional[Dict[str, Any]]:
        """Get cached result if exists"""
        key = self._generate_cache_key(message, has_attachments)
        self.stats["total_requests"] += 1
        
        if key in self.cache:
            # Move to front to maintain LRU order
            self.cache.move_to_end(key)
            self.stats["hits"] += 1
            self.stats["hit_rate"] = self.stats["hits"] / self.stats["total_requests"]
            return self.cache[key]
        
        self.stats["misses"] += 1
        self.stats["hit_rate"] = self.stats["hits"] / self.stats["total_requests"]
        return None
    
    def set(self, message: str, has_attachments: bool, result: Dict[str, Any]):
        """Add to cache, evicting LRU if necessary"""
        key = self._generate_cache_key(message, has_attachments)
        
        if key in self.cache:
            # Update existing entry and move to front
            self.cache.move_to_end(key)
        elif len(self.cache) >= self.max_size:
            # Evict LRU (first item)
            self.cache.popitem(last=False)
        
        self.cache[key] = result
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return self.stats.copy()
    
    def clear(self):
        """Clear all cache entries and reset statistics"""
        self.cache.clear()
        self.stats = {
            "hits": 0,
            "misses": 0,
            "total_requests": 0,
            "hit_rate": 0.0
        }


# Global cache instance
_classifier_cache = QueryClassifierCache()


def analyze_query_cached(message: str, has_attachments: bool = False) -> Dict[str, Any]:
    """
    Main entry point: analyze query with cache
    
    Returns:
        Classification result with timing information and token usage
    """
    start_time = time.time()
    
    # Check cache first
    cached_result = _classifier_cache.get(message, has_attachments)
    
    if cached_result:
        result = cached_result.copy()
        result["response_time_ms"] = round((time.time() - start_time) * 1000, 2)
        result["cache_hit"] = True
        return result
    
    # Cache miss: call ML classifier
    result = QueryAnalyzer.analyze_query(message, has_attachments)
    
    # Add to cache
    _classifier_cache.set(message, has_attachments, result.copy())
    
    result["response_time_ms"] = round((time.time() - start_time) * 1000, 2)
    result["cache_hit"] = False
    return result


def get_query_classifier_stats() -> Dict[str, Any]:
    """Get query classifier cache statistics"""
    return _classifier_cache.get_stats()