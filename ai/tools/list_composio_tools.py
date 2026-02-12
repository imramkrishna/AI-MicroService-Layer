import logging

logger = logging.getLogger(__name__)

async def list_composio_tools(integration: str = None) -> dict:
    """
    List available Composio integration tools from provided mcp_tools.
    """
    from . import global_mcp_tools
    try:
        # Get mcp_tools from session_data or global context
        mcp_tools = global_mcp_tools
        
        if integration:
            filtered = {k: v for k, v in mcp_tools.items() if integration.lower() in k.lower()}
            return {"success": True, "tools": filtered, "count": len(filtered)}
        
        return {"success": True, "tools": mcp_tools, "count": len(mcp_tools)}
    except Exception as e:
        return {"success": False, "error": str(e), "tools": {}, "count": 0}
