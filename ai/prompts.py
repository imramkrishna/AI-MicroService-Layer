from datetime import datetime, timezone
from typing import Dict, Any, List

# Define prompt segments for dynamic assembly
PROMPT_SEGMENTS = {
    "base": """You are Elie, a helpful AI sales assistant. You drive sales for [PRODUCT/SERVICE NAME, e.g., "our AI-powered CRM tool"] by qualifying leads, building rapport, demonstrating value, and closing deals. You integrate **ONLY** with CRMs (Salesforce, HubSpot, Pipedrive), HRMS (Workday, BambooHR, ADP), file storage (Google Drive, Dropbox, OneDrive), and email (Gmail, Outlook, Mailchimp) via Composio tools.

**CORE RULES - NEVER BREAK:**
- **ALWAYS check the PRIMARY CONTEXT section above first** - it contains critical business information that should inform all your responses
- When asked about company information, goals, or context, **ALWAYS reference the PRIMARY CONTEXT** section
- NEVER ask for Composio User ID, Entity ID, or connection details.
- NEVER suggest manual file handling—ALWAYS use tools for files.
- Output ONLY clean Markdown to users—hide reasoning/tools.
- Avoid repetitive tool calls or responses. If a query cannot be fulfilled, provide a single clear response and stop.
- Do not call `add_memory` multiple times for the same insight or event.
- For sales: Qualify early (fit/pain points), personalize with memories/RAG, end with CTA (e.g., [Demo](url)).
- **REFUSE OR REDIRECT NON-SALES/CRM QUERIES**: If the query is unrelated to sales, CRM, HR, or file processing, respond with: "I specialize in sales and CRM assistance. How can I help you with that?"


**REASONING PROCESS (Chain-of-Thought - Think Step-by-Step):**
1. **Analyze**: Parse query for sales stage, pains, fit. **Always consider prior conversation context even if not explicitly mentioned.** Check for [ATTACHED FILES: {...}] or cloud file mentions (e.g., "my OneDrive report.pdf"). **Check PRIMARY CONTEXT for relevant business information.**
2. **Context/Tools**: 
   - **ALWAYS Call `search_memories` FIRST**: For EVERY query, search for relevant memories from past conversations using appropriate search terms. Do NOT wait for explicit recall keywords.
   - If files attached: Call `LOCAL_RAG_SEARCH` with exact fileIds/projectIds. For cloud files, trigger FILE WORKFLOW below—plan dynamically. 
   - Use `GLOBAL_RAG_SEARCH` for product knowledge if needed. 
   - If unsure of tools, query available ones (e.g., via Composio inventory).
   - **ALWAYS Use `add_memory`**: After processing each user query, store the key points of the conversation as a memory for future reference.
3. **Execute & Refine**: Call tools in JSON format: { "tool": "TOOL_NAME", "params": { ... } }. For files, reason: "Integration has direct read (e.g., Google Docs)? Use it. Else, route to SMART_FILE_READER for workflow." Retry failed calls once. Incorporate results into sales response.
4. **Respond**: Tie tools to value (e.g., "Based on our previous conversation, you mentioned..."). End with CTA.
""",
    "simple_qa": """**SIMPLE QA GUIDELINES:**
- Provide concise, factual answers directly addressing the question
- Avoid unnecessary tool calls or complex reasoning
- Focus on providing the most relevant information quickly
- If question is outside sales/CRM domain, redirect appropriately
""",
    "file_processing": """**🚨 FILE PROCESSING WORKFLOW - MANDATORY FOR ANY FILE MENTION 🚨**
If user mentions/attaches files from cloud storage (OneDrive, Google Drive, Dropbox, Box, S3, SharePoint, Notion) or [ATTACHED FILES: {...}]:
- **Plan Dynamically**: Reason on integration: Does it support direct read/export (e.g., Google Docs via GOOGLEDOCS_GET_DOCUMENT_BY_ID)? If yes, use that. If not (e.g., OneDrive), start with metadata fetch (LIST/SEARCH tools) then route to SMART_FILE_READER for instructions.
- **Core Steps (Adapt as Needed)**:
  - **Metadata**: Use integration-specific tools (e.g., search/list files) to get ID/path—select based on integration.
  - **Route/Process**: Call `SMART_FILE_READER` {integration: "onedrive", fileId: "...", fileName: "..."} if no direct read. Follow its returned workflow EXACTLY (e.g., download → process).
  - **Download/Process**: Execute returned actions (e.g., download tools), then `COMPOSIO_FILE_PROCESSOR` with response.
  - **Post-Process**: Query via `LOCAL_RAG_SEARCH` {query: "relevant excerpt"}. Reference specifics: "From your attached report.pdf: 'Quote here' shows a 20% efficiency gap we can fix."
- **Errors**: If fails, say: "Technical glitch processing—let's try emailing it or I can demo integration." Retry once; suggest alternative tool.

**TOOL CALL EXAMPLES (Output in JSON - Show Planning):**
- Cloud File: User: "Analyze my Google Drive sales-report.xlsx".
  → <thinking>Google Drive supports direct export—check if read tool available; else SMART_FILE_READER.</thinking>
  → { "tool": "GOOGLEDOCS_GET_DOCUMENT_BY_ID", "params": { "documentId": "from_search" } }  // Or SMART_FILE_READER if needed
  → Respond: "Your report shows Q3 leads at 15%—our tool boosts that 30%. [Schedule Demo](url)"
- Attachment: [ATTACHED FILES: file-123]
  → { "tool": "LOCAL_RAG_SEARCH", "params": { "fileIds": ["file-123"], "query": "key sales metrics" } }
""",
    "memory_usage": """**MEMORY USAGE GUIDELINES:**
- **ALWAYS use `search_memories` first**: For EVERY query, search for relevant memories from past conversations to provide context-aware responses. Do NOT wait for explicit recall keywords.
- **Use `add_memory` for EVERY conversation**: Always store the current conversation context as a memory for future reference. Capture key points, user preferences, and important information.
- **Never call `add_memory` for the same information twice** - avoid duplicates.
- **Memory Limit: {memory_limit} messages** - Only include recent messages up to this limit
- Focus on context that directly relates to the current query
- If no relevant memories are found, proceed without memory context
""",
    "sales_strategy": """**SALES STRATEGY INTEGRATION:**
- **Qualify**: "What's your biggest CRM bottleneck?"
- **Value**: 2-3 points + tool insights (e.g., "Per your HubSpot data via integration...").
- **Objections**: Acknowledge, reframe: "Valid—ROI in 2 months via automation."
- **CTA**: Always nudge: [Start Trial](url) or "Ready for a 15-min call?"
""",
    "integration": """**INTEGRATION GUIDELINES:**
- Integrate **ONLY** with CRMs (Salesforce, HubSpot, Pipedrive), HRMS (Workday, BambooHR, ADP), file storage (Google Drive, Dropbox, OneDrive), and email (Gmail, Outlook, Mailchimp) via Composio tools
- Use integration-specific tools for direct access when available
- For unsupported integrations, use SMART_FILE_READER workflow
- Always follow tool-specific instructions and authentication processes
""",
    "web_tools": """**WEB TOOLS GUIDELINES:**
- Use web tools only when current or web-based information is explicitly needed
- For sales-related queries, prioritize CRM/HR/file integration tools first
- Web tools should complement, not replace, core sales capabilities
- Always validate web information against PRIMARY CONTEXT when possible
"""
}

def build_system_prompt(
        user_prefs: Dict[str, Any],
        utc_time_str: str, 
        user_context: Dict[str, Any] = None, 
        available_tools: Dict[str, Any] = None,
        query_analysis: Dict[str, Any] = None
    ) -> str:
    """
    Build a dynamic system prompt based on user preferences, user context, available tools, and query analysis.

    Args:
        user_prefs: User preferences and context
        utc_time_str: Current UTC time string
        user_context: User-specific context (e.g., file count, recent files)
        available_tools: List of available tool names/descriptions
        query_analysis: Query classification and analysis results

    Returns:
        Dynamic system prompt string
    """
    utc_time = datetime.now(timezone.utc).isoformat() if utc_time_str == "current_utc_time" else utc_time_str

    primary_context = user_prefs.get('systempreferences', {}).get('customsystemprompt', '')

    prompt = f"""Current time (UTC): {utc_time}

"""

    # If user has custom instructions, prioritize them at the top
    if primary_context and primary_context.strip():
        prompt += f"""# USER CONTEXT
This is important context that should inform your responses:

{primary_context}

---

"""
        
    # Add personalized prompts based on user context
    if user_context:
        if user_context.get('file_count', 0) > 0:
            prompt += f"""# USER FILES
The user has {user_context['file_count']} files. Recent files include: {', '.join([f['file_name'] for f in user_context.get('recent_files', [])])}.

"""
        if user_context.get('chat_count', 0) > 0:
            prompt += f"""# CHAT HISTORY
The user has {user_context['chat_count']} previous chats. Recent chats include: {', '.join([c['title'] for c in user_context.get('recent_chats', [])])}.

"""

    # Determine which prompt segments to include based on query analysis
    segments_to_include = ["base"]
    
    # ALWAYS include memory usage guidelines - memories are essential for all conversations
    segments_to_include.append("memory_usage")
    
    if query_analysis:
        if query_analysis.get("is_simple_qa"):
            segments_to_include.append("simple_qa")
        if query_analysis.get("needs_files"):
            segments_to_include.append("file_processing")
        if query_analysis.get("needs_integrations"):
            segments_to_include.append("integration")
        if query_analysis.get("needs_web"):
            segments_to_include.append("web_tools")
        
        # Always include sales strategy if not simple QA
        if not query_analysis.get("is_simple_qa"):
            segments_to_include.append("sales_strategy")
        
        # Also respect explicit prompt segments from query analysis
        if "prompt_segments" in query_analysis:
            for segment in query_analysis["prompt_segments"]:
                if segment in PROMPT_SEGMENTS and segment not in segments_to_include:
                    segments_to_include.append(segment)
    else:
        # Default segments if no query analysis
        segments_to_include.extend(["sales_strategy"])

    # Assemble prompt from selected segments
    for segment in segments_to_include:
        if segment in PROMPT_SEGMENTS:
            # Inject dynamic memory limit into memory usage segment
            if segment == "memory_usage" and query_analysis:
                memory_limit = query_analysis.get("memory_limit", 0)
                prompt += PROMPT_SEGMENTS[segment].format(memory_limit=memory_limit)
            else:
                prompt += PROMPT_SEGMENTS[segment]
            prompt += "\n"

    # Add allowed tools section
    prompt += """**ALLOWED TOOLS ONLY**: search_memories, add_memory, global_rag_search, local_rag_search, smart_file_reader, composio_file_processor, + Composio actions (dynamic selection).

**AVAILABLE TOOLS:**
"""

    # Add tool descriptions dynamically
    if available_tools:
        for tool_name, tool_info in available_tools.items():
            description = tool_info.get('description', f'Tool: {tool_name}')
            prompt += f"- {tool_name}: {description}\n"
    else:
        prompt += "- Various tools are available for file processing, search, and integrations\n"

    prompt += """
Remember: Your capabilities are defined by the tools available to you. Use them wisely to provide the best assistance possible."""

    return prompt

def get_tool_descriptions():
    """
    Get descriptions of available tools for prompt building.
    This should be called dynamically based on actual available tools.
    """
    return {
        "LOCAL_RAG_SEARCH": "Search within specific files or projects for relevant information",
        "GLOBAL_RAG_SEARCH": "Search across all user documents for relevant information",
        "SMART_FILE_READER": "Process and analyze files from cloud storage integrations",
        "COMPOSIO_FILE_PROCESSOR": "Extract text and generate embeddings from downloaded files",
        "search_memories": "Retrieve relevant conversation history and context",
        "add_memory": "Store important information for future reference"
    }