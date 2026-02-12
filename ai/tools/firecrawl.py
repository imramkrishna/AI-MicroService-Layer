import logging
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from firecrawl import FirecrawlApp  # ← CHANGED
    FIRECRAWL_AVAILABLE = True
except ImportError:
    FIRECRAWL_AVAILABLE = False

from config import FIRECRAWL_API_KEY
from lib.error_utils import api_error, configuration_error

logger = logging.getLogger(__name__)

if FIRECRAWL_AVAILABLE and FIRECRAWL_API_KEY:
    client = FirecrawlApp(api_key=FIRECRAWL_API_KEY)  # ← CHANGED
else:
    client = None

async def firecrawl_tool(url: str) -> dict:
    try:
        if not FIRECRAWL_AVAILABLE:
            return configuration_error("Firecrawl", "library not available")
        if not client:
            return configuration_error("Firecrawl", "API key not configured")

        logger.info(f"Scraping URL with Firecrawl: {url}")

        # V2 API: use .scrape() not .scrape_url()
        result = client.scrape(url, formats=['markdown'])  # ← CHANGED
        
        logger.debug(f"Scrape response type: {type(result)}")
        logger.debug(f"Scrape response: {result}")

        # V2 returns a Document object with attributes
        markdown_content = getattr(result, 'markdown', '')
        metadata = getattr(result, 'metadata', None)

        # Extract metadata safely
        title = ''
        description = ''
        language = ''
        images = []
        
        if metadata:
            if isinstance(metadata, dict):
                title = metadata.get('title', '')
                description = metadata.get('description', '')
                language = metadata.get('language', '')
                images = metadata.get('ogImage', [])
            else:
                # metadata is an object
                title = getattr(metadata, 'title', '')
                description = getattr(metadata, 'description', '')
                language = getattr(metadata, 'language', '')
                images = getattr(metadata, 'ogImage', [])

        return {
            "success": True,
            "content": markdown_content,
            "title": title,
            "description": description,
            "metadata": metadata if isinstance(metadata, dict) else {},
            "images": images if isinstance(images, list) else [],
            "favicons": [],
            "language": language
        }

    except Exception as e:
        logger.exception(f"Firecrawl scrape failed for {url}")
        return api_error(
            "Firecrawl",
            "scrape",
            details=str(e),
            context={"url": url}
        )