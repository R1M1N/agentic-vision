"""
Tool Executor

Executes vision tools based on LLM function calls.
Bridges between LLM tool calls and actual implementations.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

from .definitions import VISION_TOOLS, get_tool_by_name, get_tool_names
from .implementations import VisionTools, get_model_manager

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Result from tool execution"""
    tool_name: str
    success: bool
    result: Any = None
    error: Optional[str] = None
    execution_time: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "result": self.result,
            "error": self.error,
            "execution_time": self.execution_time,
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


class ToolExecutor:
    """
    Executes vision tools from LLM function calls.
    
    Example:
        executor = ToolExecutor()
        
        # Execute from function call
        result = executor.execute(
            tool_name="describe_screen",
            arguments={"detail_level": "detailed"}
        )
        
        # Parse and execute from OpenAI format
        result = executor.execute_from_openai(function_call)
    """
    
    def __init__(self, tools: Optional[VisionTools] = None):
        self.tools = tools or VisionTools()
        self._call_history: List[ToolResult] = []
    
    def execute(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """
        Execute a tool by name with arguments.
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Tool arguments
            
        Returns:
            ToolResult with execution outcome
        """
        arguments = arguments or {}
        start_time = time.time()
        
        # Check if tool exists
        if tool_name not in get_tool_names():
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Unknown tool: {tool_name}",
                execution_time=time.time() - start_time,
            )
        
        # Get the implementation method
        method = getattr(self.tools, tool_name, None)
        if method is None:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool not implemented: {tool_name}",
                execution_time=time.time() - start_time,
            )
        
        # Execute
        try:
            result = method(**arguments)
            tool_result = ToolResult(
                tool_name=tool_name,
                success=True,
                result=result,
                execution_time=time.time() - start_time,
            )
        except Exception as e:
            logger.error(f"Tool execution error ({tool_name}): {e}")
            tool_result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=str(e),
                execution_time=time.time() - start_time,
            )
        
        self._call_history.append(tool_result)
        return tool_result
    
    def execute_from_openai(
        self,
        function_call: Dict[str, Any],
    ) -> ToolResult:
        """
        Execute from OpenAI function call format.
        
        Args:
            function_call: {"name": "...", "arguments": "..."}
        """
        tool_name = function_call.get("name")
        arguments_str = function_call.get("arguments", "{}")
        
        if isinstance(arguments_str, str):
            try:
                arguments = json.loads(arguments_str)
            except json.JSONDecodeError:
                arguments = {}
        else:
            arguments = arguments_str
        
        return self.execute(tool_name, arguments)
    
    def execute_from_anthropic(
        self,
        tool_use: Dict[str, Any],
    ) -> ToolResult:
        """
        Execute from Anthropic tool use format.
        
        Args:
            tool_use: {"name": "...", "input": {...}}
        """
        tool_name = tool_use.get("name")
        arguments = tool_use.get("input", {})
        
        return self.execute(tool_name, arguments)
    
    def batch_execute(
        self,
        calls: List[Dict[str, Any]],
    ) -> List[ToolResult]:
        """Execute multiple tool calls."""
        return [
            self.execute(
                call.get("name") or call.get("tool_name"),
                call.get("arguments") or call.get("input", {}),
            )
            for call in calls
        ]
    
    def get_history(self, limit: int = 10) -> List[ToolResult]:
        """Get recent call history."""
        return self._call_history[-limit:]
    
    def clear_history(self):
        """Clear call history."""
        self._call_history.clear()
    
    def unload_models(self):
        """Unload vision models to free VRAM."""
        self.tools.manager.unload()


class VisionAssistant:
    """
    High-level vision assistant for Desktop AI Agents.
    
    Combines tool execution with common workflows.
    
    Example:
        assistant = VisionAssistant()
        
        # Common operations
        screen_desc = assistant.look()
        element_loc = assistant.find("submit button")
        click_coord = assistant.where_to_click("close the dialog")
    """
    
    def __init__(self):
        self.executor = ToolExecutor()
    
    def look(self, detail: str = "normal") -> str:
        """Look at the screen and describe it."""
        result = self.executor.execute("describe_screen", {"detail_level": detail})
        if result.success:
            return result.result.get("description", "")
        return f"Error: {result.error}"
    
    def find(self, element: str) -> Dict[str, Any]:
        """Find a UI element."""
        result = self.executor.execute("find_element", {"description": element})
        return result.result if result.success else {"error": result.error}
    
    def read(self) -> str:
        """Read text on screen."""
        result = self.executor.execute("read_text", {})
        if result.success:
            return result.result.get("text", "")
        return f"Error: {result.error}"
    
    def ask(self, question: str) -> str:
        """Ask a question about the screen."""
        result = self.executor.execute("ask_about_screen", {"question": question})
        if result.success:
            return result.result.get("answer", "")
        return f"Error: {result.error}"
    
    def where_to_click(self, action: str) -> Optional[Dict[str, int]]:
        """Get coordinates for a click action."""
        result = self.executor.execute("get_click_target", {"action_description": action})
        if result.success and result.result.get("x"):
            return {"x": result.result["x"], "y": result.result["y"]}
        return None
    
    def what_next(self, goal: str) -> str:
        """Get suggested next action for a goal."""
        result = self.executor.execute("suggest_action", {"goal": goal})
        if result.success:
            return result.result.get("suggested_action", "")
        return f"Error: {result.error}"
    
    def verify(self, state: str) -> bool:
        """Verify if screen is in expected state."""
        result = self.executor.execute("verify_state", {"expected_state": state})
        if result.success:
            return result.result.get("verified", False)
        return False
    
    def wait_for(self, element: str, timeout: int = 10) -> bool:
        """Wait for element to appear."""
        result = self.executor.execute(
            "wait_for_element",
            {"element_description": element, "timeout_seconds": timeout}
        )
        if result.success:
            return result.result.get("found", False)
        return False
    
    def has_error(self) -> bool:
        """Check if there's an error on screen."""
        result = self.executor.execute("check_for_errors", {})
        if result.success:
            return result.result.get("has_errors", False)
        return False
    
    def capture(self) -> Dict[str, Any]:
        """Capture the screen."""
        result = self.executor.execute("capture_screen", {})
        return result.result if result.success else {}
    
    def unload(self):
        """Unload models to free memory."""
        self.executor.unload_models()


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_vision_tools() -> List[Dict]:
    """Get all tool definitions."""
    from .definitions import get_tool_definitions
    return get_tool_definitions()


def execute_tool(name: str, **kwargs) -> ToolResult:
    """Quick tool execution."""
    executor = ToolExecutor()
    return executor.execute(name, kwargs)


def create_vision_assistant() -> VisionAssistant:
    """Create a vision assistant."""
    return VisionAssistant()
