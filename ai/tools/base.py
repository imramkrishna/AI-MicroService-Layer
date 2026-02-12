from pydantic import BaseModel
from typing import Any, Dict, Type
import logging
from lib.error_utils import ProcessingError

logger = logging.getLogger(__name__)

class Tool:
    def __init__(self, name: str, description: str, parameters: Type[BaseModel]):
        self.name = name
        self.description = description
        self.parameters = parameters

    async def execute(self, **kwargs) -> Any:
        raise NotImplementedError

    def get_schema(self) -> Dict:
        """Get JSON schema for the tool parameters"""
        schema = self.parameters.model_json_schema()
        return self._clean_schema(schema)
    
    def _clean_schema(self, schema: Dict) -> Dict:
        """Remove additionalProperties from schema recursively"""
        return self._clean_schema_static(schema)

    @staticmethod
    def _clean_schema_static(schema: Dict) -> Dict:
        """Remove additionalProperties and other Gemini-incompatible fields"""
        if isinstance(schema, dict):
            # Remove problematic fields
            cleaned = {k: v for k, v in schema.items() 
                    if k not in ('additionalProperties', 'title', '$defs')}
            
            # Recursively clean nested structures
            if 'properties' in cleaned:
                cleaned['properties'] = {
                    k: Tool._clean_schema_static(v) 
                    for k, v in cleaned['properties'].items()
                }
            if 'items' in cleaned:
                cleaned['items'] = Tool._clean_schema_static(cleaned['items'])
            
            return cleaned
        return schema

    def __getitem__(self, key):
        if key == "declaration":
            return {
                "name": self.name,
                "description": self.description,
                "parameters": self.get_schema()
            }
        elif key == "execute":
            return self.execute
        raise KeyError(key)

    def validate_and_execute(self, **kwargs) -> Any:
        """Validate parameters and execute"""
        try:
            validated = self.parameters(**kwargs)
            return self.execute(**validated.dict())
        except Exception as e:
            logger.error(f"Tool {self.name} execution failed: {e}")
            #return {"success": False, "error": str(e)}
            raise ProcessingError(f"Tool {self.name} execution failed", details=str(e)) from e


def tool(name: str, description: str, parameters: Type[BaseModel]):
    def decorator(func):
        schema = parameters.model_json_schema()
        schema = Tool._clean_schema_static(schema)
        return {
            "declaration": {
                "name": name,
                "description": description,
                "parameters": schema
            },
            "execute": func
        }
    return decorator