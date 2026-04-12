"""
viseon.tools - Vision Tools for Desktop AI Agent

Comprehensive toolkit of vision capabilities for LLM tool-calling.
Designed to be the "eyes" of a Desktop AI Agent powered by a thinking model.

Includes 45 tools across 10 categories:
- Screen capture and analysis
- GUI element detection
- OCR and text extraction
- Object detection
- Visual Q&A
- Action prediction
- Image/document analysis
- Utility functions
"""

from .definitions import (
    VISION_TOOLS,
    TOOL_CATEGORIES,
    get_tool_definitions,
    get_tool_names,
    get_tool_by_name,
    get_tools_by_category,
    get_all_categories,
    format_for_openai,
    format_for_anthropic,
)

from .implementations import (
    VisionTools,
    VisionModelManager,
    get_model_manager,
)

from .executor import (
    ToolExecutor,
    ToolResult,
    VisionAssistant,
    get_vision_tools,
    execute_tool,
    create_vision_assistant,
)


__all__ = [
    # Definitions
    "VISION_TOOLS",
    "TOOL_CATEGORIES",
    "get_tool_definitions",
    "get_tool_names",
    "get_tool_by_name",
    "get_tools_by_category",
    "get_all_categories",
    "format_for_openai",
    "format_for_anthropic",
    
    # Implementations
    "VisionTools",
    "VisionModelManager",
    "get_model_manager",
    
    # Executor
    "ToolExecutor",
    "ToolResult",
    "VisionAssistant",
    "get_vision_tools",
    "execute_tool",
    "create_vision_assistant",
]
