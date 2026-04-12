"""
Agent Support Module

Provides observation-verification support for autonomous workflows.
Helps thinking models with visual observation, action verification, and error recovery.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class Observation:
    """Structured observation of screen state"""
    timestamp: float
    description: str
    app_name: Optional[str]
    window_title: Optional[str]
    interactive_elements: List[Dict[str, Any]]
    current_focus: Optional[str]
    blocking_elements: List[str]  # Popups, dialogs, etc.
    suggested_actions: List[str]
    screen_hash: str
    
    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "description": self.description,
            "app_name": self.app_name,
            "window_title": self.window_title,
            "interactive_elements": self.interactive_elements,
            "current_focus": self.current_focus,
            "blocking_elements": self.blocking_elements,
            "suggested_actions": self.suggested_actions,
        }


@dataclass 
class ActionResult:
    """Result of action verification"""
    success: bool
    action_description: str
    before_state: str
    after_state: str
    changes_detected: List[str]
    error_message: Optional[str] = None
    suggestions: List[str] = field(default_factory=list)


class AgentSupport:
    """
    Provides vision support for autonomous agent workflows.
    
    Example:
        agent = AgentSupport()
        
        # Get structured observation
        obs = agent.observe()
        print(obs.interactive_elements)
        print(obs.suggested_actions)
        
        # Verify action succeeded
        result = agent.verify_action("clicked submit button")
        if not result.success:
            print(result.suggestions)
    """
    
    def __init__(self):
        self._vlm = None
        self._last_observation: Optional[Observation] = None
        self._last_image: Optional[Image.Image] = None
    
    def _get_vlm(self):
        """Get VLM for analysis"""
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def _capture_screen(self) -> Image.Image:
        """Capture current screen"""
        from ..tools.implementations import _capture_screen
        return _capture_screen()
    
    def observe(
        self,
        image: Optional[Image.Image] = None,
        focus_on: Optional[str] = None,
    ) -> Observation:
        """
        Create structured observation of current screen.
        
        Args:
            image: Optional screen image (captures if not provided)
            focus_on: Optional focus area/element
            
        Returns:
            Structured observation
        """
        if image is None:
            image = self._capture_screen()
        
        vlm = self._get_vlm()
        
        # Get comprehensive description
        prompt = """Analyze this screen and provide:
1. What application/website is shown
2. Main interactive elements visible (buttons, links, inputs)
3. Any blocking elements (popups, dialogs, overlays)
4. What the user could do next

Be concise but comprehensive."""
        
        if focus_on:
            prompt += f"\n\nFocus particularly on: {focus_on}"
        
        result = vlm.query(image, prompt)
        description = result.answer or result.text
        
        # Get specific elements
        elements_result = vlm.query(
            image,
            "List the top 5 interactive elements (buttons, links, inputs) with their approximate positions as percentages."
        )
        
        # Parse elements (simplified)
        elements = self._parse_elements(elements_result.answer or elements_result.text)
        
        # Check for blockers
        blocker_result = vlm.query(
            image,
            "Are there any popups, dialogs, modals, or overlays? List them if yes, say 'none' if no."
        )
        blockers = self._parse_blockers(blocker_result.answer or blocker_result.text)
        
        # Get suggestions
        suggest_result = vlm.query(
            image,
            "What are the 3 most likely actions a user would take on this screen?"
        )
        suggestions = self._parse_suggestions(suggest_result.answer or suggest_result.text)
        
        import hashlib
        screen_hash = hashlib.md5(image.tobytes()[:10000]).hexdigest()[:8]
        
        obs = Observation(
            timestamp=time.time(),
            description=description,
            app_name=self._extract_app_name(description),
            window_title=None,
            interactive_elements=elements,
            current_focus=focus_on,
            blocking_elements=blockers,
            suggested_actions=suggestions,
            screen_hash=screen_hash,
        )
        
        self._last_observation = obs
        self._last_image = image
        
        return obs
    
    def verify_action(
        self,
        action_description: str,
        expected_result: Optional[str] = None,
    ) -> ActionResult:
        """
        Verify if an action succeeded.
        
        Args:
            action_description: What action was performed
            expected_result: Optional expected outcome
            
        Returns:
            ActionResult with success status and details
        """
        current_image = self._capture_screen()
        vlm = self._get_vlm()
        
        # Get before/after descriptions
        before_desc = self._last_observation.description if self._last_observation else "Unknown"
        
        after_result = vlm.query(current_image, "Briefly describe the current screen state.")
        after_desc = after_result.answer or after_result.text
        
        # Check for changes
        changes = []
        if self._last_image is not None:
            from ..memory import get_comparator
            comp = get_comparator()
            diff = comp.compare(current_image, self._last_image, detailed=False)
            if diff.get("changed"):
                changes.append(f"Screen changed {diff.get('change_percentage', 0):.1f}%")
        
        # Verify expected result
        success = True
        error_msg = None
        suggestions = []
        
        if expected_result:
            verify_result = vlm.query(
                current_image,
                f"Verify: {expected_result}. Is this true? Answer YES or NO, then explain briefly."
            )
            verify_text = verify_result.answer or verify_result.text
            success = verify_text.strip().lower().startswith("yes")
            
            if not success:
                error_msg = verify_text
                # Get suggestions
                suggest_result = vlm.query(
                    current_image,
                    f"The action '{action_description}' may have failed. What should be done next?"
                )
                suggestions = [suggest_result.answer or suggest_result.text]
        else:
            # Check for error states
            error_check = vlm.query(
                current_image,
                "Are there any error messages, warnings, or failure indicators visible?"
            )
            error_text = error_check.answer or error_check.text
            if any(word in error_text.lower() for word in ["error", "warning", "failed", "failure"]):
                success = False
                error_msg = error_text
        
        # Update state
        self._last_image = current_image
        
        return ActionResult(
            success=success,
            action_description=action_description,
            before_state=before_desc,
            after_state=after_desc,
            changes_detected=changes,
            error_message=error_msg,
            suggestions=suggestions,
        )
    
    def detect_blockers(self) -> List[Dict[str, Any]]:
        """Detect elements blocking the workflow"""
        image = self._capture_screen()
        vlm = self._get_vlm()
        
        result = vlm.query(
            image,
            """Identify any elements that might block user workflow:
1. Popups or dialogs
2. Cookie consent banners
3. Login prompts
4. Error messages
5. Loading indicators

For each, describe: type, message, and how to dismiss it."""
        )
        
        text = result.answer or result.text
        
        # Parse blockers
        blockers = []
        if "none" not in text.lower() and "no " not in text.lower()[:20]:
            blockers.append({
                "type": "blocking_element",
                "description": text,
            })
        
        return blockers
    
    def suggest_recovery(
        self,
        failed_action: str,
        error_context: Optional[str] = None,
    ) -> List[str]:
        """Suggest recovery actions after a failure"""
        image = self._capture_screen()
        vlm = self._get_vlm()
        
        context = f" Error: {error_context}" if error_context else ""
        result = vlm.query(
            image,
            f"The action '{failed_action}' failed.{context} Suggest 3 alternative approaches to achieve the goal."
        )
        
        return [result.answer or result.text]
    
    def is_correct_screen(
        self,
        expected_description: str,
    ) -> Tuple[bool, str]:
        """Check if current screen matches expectation"""
        image = self._capture_screen()
        vlm = self._get_vlm()
        
        result = vlm.query(
            image,
            f"Does this screen match: '{expected_description}'? Answer YES or NO, then explain."
        )
        
        text = result.answer or result.text
        is_correct = text.strip().lower().startswith("yes")
        
        return is_correct, text
    
    def _parse_elements(self, text: str) -> List[Dict]:
        """Parse interactive elements from text"""
        elements = []
        lines = text.split('\n')
        for line in lines:
            if any(word in line.lower() for word in ['button', 'link', 'input', 'field', 'icon']):
                elements.append({"description": line.strip()})
        return elements[:10]
    
    def _parse_blockers(self, text: str) -> List[str]:
        """Parse blocking elements"""
        if "none" in text.lower() or "no " in text.lower()[:10]:
            return []
        return [line.strip() for line in text.split('\n') if line.strip()]
    
    def _parse_suggestions(self, text: str) -> List[str]:
        """Parse suggested actions"""
        suggestions = []
        for line in text.split('\n'):
            line = line.strip()
            if line and not line.endswith(':'):
                # Remove numbering
                if line[0].isdigit() and len(line) > 2:
                    line = line[2:].strip()
                if line.startswith('-'):
                    line = line[1:].strip()
                suggestions.append(line)
        return suggestions[:5]
    
    def _extract_app_name(self, description: str) -> Optional[str]:
        """Extract app name from description"""
        common_apps = [
            "Chrome", "Firefox", "Safari", "Edge",
            "VS Code", "Visual Studio", "PyCharm", "Sublime",
            "Slack", "Discord", "Teams", "Zoom",
            "Word", "Excel", "PowerPoint", "Outlook",
            "Gmail", "YouTube", "Twitter", "Facebook",
            "Terminal", "Explorer", "Finder",
        ]
        
        for app in common_apps:
            if app.lower() in description.lower():
                return app
        return None


# =============================================================================
# AGENT SUPPORT TOOLS
# =============================================================================

AGENT_TOOLS = [
    {
        "name": "observe_for_action",
        "description": "Get a structured observation of the current screen for planning next actions.",
        "parameters": {
            "type": "object",
            "properties": {
                "focus_on": {
                    "type": "string",
                    "description": "Optional element/area to focus on"
                }
            },
            "required": []
        }
    },
    {
        "name": "verify_action_result",
        "description": "Verify if a previous action succeeded by comparing before/after states.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "The action that was performed"
                },
                "expected_result": {
                    "type": "string",
                    "description": "What should have happened"
                }
            },
            "required": ["action"]
        }
    },
    {
        "name": "detect_blockers",
        "description": "Detect any popups, dialogs, or elements blocking the workflow.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "suggest_alternatives",
        "description": "Get alternative approaches after an action failed.",
        "parameters": {
            "type": "object",
            "properties": {
                "failed_action": {
                    "type": "string",
                    "description": "The action that failed"
                },
                "error": {
                    "type": "string",
                    "description": "Error message if any"
                }
            },
            "required": ["failed_action"]
        }
    },
]


def get_agent_tool_definitions() -> List[Dict]:
    """Get agent support tool definitions"""
    return AGENT_TOOLS


# Global instance
_agent_support: Optional[AgentSupport] = None


def get_agent_support() -> AgentSupport:
    """Get or create global agent support"""
    global _agent_support
    if _agent_support is None:
        _agent_support = AgentSupport()
    return _agent_support


def observe() -> Observation:
    """Quick observation"""
    return get_agent_support().observe()


def verify(action: str, expected: Optional[str] = None) -> ActionResult:
    """Quick verification"""
    return get_agent_support().verify_action(action, expected)
