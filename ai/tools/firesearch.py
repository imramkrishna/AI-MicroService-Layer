import logging
import os
import sys
from pydantic import BaseModel

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from firecrawl import FirecrawlApp
    FIRECRAWL_AVAILABLE = True
except ImportError:
    FIRECRAWL_AVAILABLE = False

from config import FIRECRAWL_API_KEY
from lib.error_utils import api_error, configuration_error
from .base import tool

logger = logging.getLogger(__name__)

client = (
    FirecrawlApp(api_key=FIRECRAWL_API_KEY)
    if FIRECRAWL_AVAILABLE and FIRECRAWL_API_KEY
    else None
)

class FiresearchParameters(BaseModel):
    query: str
    limit: int = 10


@tool(
    "firesearch",
    "Search the web using Firecrawl and return structured, serializable results.",
    FiresearchParameters,
)
async def firesearch_tool(query: str, limit: int = 10) -> dict:
    try:
        if not FIRECRAWL_AVAILABLE:
            return configuration_error("Firecrawl", "library not available")
        if not client:
            return configuration_error("Firecrawl", "API key not configured")

        logger.info(f"Firecrawl search: {query}")

        # FirecrawlApp returns a SearchData object, not a dict
        search_response = client.search(query)
        
        logger.debug(f"Search response type: {type(search_response)}")
        # Clean response to remove emojis for logging
        cleaned_response = str(search_response).encode('ascii', 'ignore').decode('ascii')
        logger.debug(f"Search response: {cleaned_response}")

        # Access the 'web' attribute directly from the object
        web_results = getattr(search_response, 'web', []) or []
        
        if not web_results:
            logger.warning(f"No web results found for query: {query}")
            return {
                "success": True,
                "query": query,
                "results": [],
                "count": 0,
            }

        cleaned_results = []
        seen_urls = set()

        # Process web results - these are also objects, not dicts
        for r in web_results:
            # Use getattr to access object attributes
            url = getattr(r, 'url', None)
            
            if not url or url in seen_urls:
                continue

            seen_urls.add(url)

            cleaned_results.append({
                "url": url,
                "title": getattr(r, 'title', ''),
                "description": getattr(r, 'description', ''),
                "source": "web",
            })

            if len(cleaned_results) >= limit:
                break

        return {
            "success": True,
            "query": query,
            "results": cleaned_results,
            "count": len(cleaned_results),
        }

    except Exception as e:
        logger.exception("Firecrawl search failed")
        return api_error("Firecrawl", "search web", details=str(e))