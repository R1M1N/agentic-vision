"""
Advanced Workflow Automation Module

Record user actions and generate automation scripts:
- Mouse and keyboard action recording
- Screen-to-action recognition using VLM
- Multi-format automation script generation
- Natural language workflow descriptions
- Workflow replay and validation
- Export to Python, JavaScript, Selenium, Playwright

Enables learning from demonstrations and generating automation.
"""

import gc
import hashlib
import json
import logging
import os
import re
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class ActionType(Enum):
    """Types of user actions"""
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    DRAG = "drag"
    SCROLL = "scroll"
    TYPE = "type"
    HOTKEY = "hotkey"
    KEY_PRESS = "key_press"
    WAIT = "wait"
    NAVIGATE = "navigate"
    SELECT = "select"
    HOVER = "hover"
    FOCUS = "focus"
    SCREENSHOT = "screenshot"


class ElementSelector(Enum):
    """Selector strategies for elements"""
    COORDINATES = "coordinates"     # (x, y)
    TEXT = "text"                   # Element with text
    ROLE = "role"                   # By role (button, link, etc)
    DESCRIPTION = "description"     # VLM description
    ACCESSIBILITY = "accessibility" # a11y selector
    CSS = "css"                     # CSS selector (if available)
    XPATH = "xpath"                 # XPath (if available)


class ExportFormat(Enum):
    """Automation export formats"""
    PYTHON = "python"
    PYAUTOGUI = "pyautogui"
    SELENIUM = "selenium"
    PLAYWRIGHT = "playwright"
    PUPPETEER = "puppeteer"
    JAVASCRIPT = "javascript"
    NATURAL_LANGUAGE = "natural_language"
    JSON = "json"


@dataclass
class ElementTarget:
    """Target element for an action"""
    selector_type: ElementSelector
    selector_value: Any
    description: str
    coordinates: Optional[Tuple[int, int]] = None
    confidence: float = 1.0
    alternatives: List["ElementTarget"] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            "selector_type": self.selector_type.value,
            "selector_value": str(self.selector_value),
            "description": self.description,
            "coordinates": self.coordinates,
            "confidence": self.confidence,
        }


@dataclass
class RecordedAction:
    """A recorded user action"""
    action_id: int
    action_type: ActionType
    timestamp: float
    target: Optional[ElementTarget]
    parameters: Dict[str, Any] = field(default_factory=dict)
    screenshot_path: Optional[str] = None
    before_state: Optional[str] = None
    after_state: Optional[str] = None
    duration_ms: float = 0.0
    success: bool = True
    
    def to_dict(self) -> Dict:
        return {
            "action_id": self.action_id,
            "type": self.action_type.value,
            "timestamp": self.timestamp,
            "target": self.target.to_dict() if self.target else None,
            "parameters": self.parameters,
            "duration_ms": self.duration_ms,
            "success": self.success,
        }
    
    def to_natural_language(self) -> str:
        """Convert action to natural language description"""
        if self.action_type == ActionType.CLICK:
            target_desc = self.target.description if self.target else "unknown element"
            return f"Click on {target_desc}"
        elif self.action_type == ActionType.DOUBLE_CLICK:
            target_desc = self.target.description if self.target else "unknown element"
            return f"Double-click on {target_desc}"
        elif self.action_type == ActionType.TYPE:
            text = self.parameters.get("text", "")
            target_desc = self.target.description if self.target else "text field"
            return f'Type "{text}" into {target_desc}'
        elif self.action_type == ActionType.SCROLL:
            direction = "down" if self.parameters.get("dy", 0) > 0 else "up"
            return f"Scroll {direction}"
        elif self.action_type == ActionType.HOTKEY:
            keys = self.parameters.get("keys", [])
            return f"Press {' + '.join(keys)}"
        elif self.action_type == ActionType.WAIT:
            duration = self.parameters.get("duration_ms", 0)
            return f"Wait {duration}ms"
        elif self.action_type == ActionType.NAVIGATE:
            url = self.parameters.get("url", "")
            return f"Navigate to {url}"
        else:
            return f"Perform {self.action_type.value}"


@dataclass
class RecordedWorkflow:
    """A complete recorded workflow"""
    workflow_id: str
    name: str
    description: str
    created_at: float
    actions: List[RecordedAction]
    total_duration_ms: float
    success_rate: float
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "description": self.description,
            "created_at": datetime.fromtimestamp(self.created_at).isoformat(),
            "actions": [a.to_dict() for a in self.actions],
            "action_count": len(self.actions),
            "total_duration_ms": self.total_duration_ms,
            "success_rate": self.success_rate,
            "tags": self.tags,
        }
    
    def to_natural_language(self) -> str:
        """Convert workflow to natural language steps"""
        lines = [f"# {self.name}", f"{self.description}", ""]
        for i, action in enumerate(self.actions, 1):
            lines.append(f"{i}. {action.to_natural_language()}")
        return "\n".join(lines)


# =============================================================================
# ACTION RECORDER
# =============================================================================

class ActionRecorder:
    """
    Records user actions for workflow automation.
    
    Example:
        recorder = ActionRecorder()
        
        # Start recording
        recorder.start("login_flow")
        
        # Record actions (manually or via hooks)
        recorder.record_click(500, 300, "Login button")
        recorder.record_type("username@email.com", "Email field")
        recorder.record_hotkey(["ctrl", "enter"])
        
        # Stop and get workflow
        workflow = recorder.stop()
        
        # Export to automation script
        script = recorder.export(workflow, ExportFormat.PYAUTOGUI)
    """
    
    def __init__(self, save_dir: Optional[Path] = None):
        self.save_dir = Path(save_dir) if save_dir else Path.home() / ".cache" / "viseon" / "automation"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        (self.save_dir / "screenshots").mkdir(exist_ok=True)
        
        self._recording = False
        self._current_workflow_name: str = ""
        self._actions: List[RecordedAction] = []
        self._action_counter = 0
        self._start_time = 0
        self._last_action_time = 0
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def _capture_screen(self) -> Image.Image:
        from ..tools.implementations import _capture_screen
        return _capture_screen()
    
    def start(self, name: str, description: str = ""):
        """Start recording a new workflow"""
        if self._recording:
            self.stop()
        
        self._recording = True
        self._current_workflow_name = name
        self._actions = []
        self._action_counter = 0
        self._start_time = time.time()
        self._last_action_time = self._start_time
        
        logger.info(f"Started recording workflow: {name}")
    
    def stop(self) -> Optional[RecordedWorkflow]:
        """Stop recording and return workflow"""
        if not self._recording:
            return None
        
        self._recording = False
        end_time = time.time()
        
        # Calculate success rate
        success_count = sum(1 for a in self._actions if a.success)
        success_rate = success_count / len(self._actions) if self._actions else 1.0
        
        workflow = RecordedWorkflow(
            workflow_id=f"wf_{int(self._start_time)}_{self._current_workflow_name.replace(' ', '_')}",
            name=self._current_workflow_name,
            description=self._generate_description(),
            created_at=self._start_time,
            actions=self._actions,
            total_duration_ms=(end_time - self._start_time) * 1000,
            success_rate=success_rate,
        )
        
        logger.info(f"Stopped recording: {len(self._actions)} actions")
        return workflow
    
    def _generate_description(self) -> str:
        """Generate workflow description from actions"""
        if not self._actions:
            return "Empty workflow"
        
        # Summarize key actions
        key_actions = []
        for action in self._actions[:5]:
            key_actions.append(action.to_natural_language())
        
        if len(self._actions) > 5:
            key_actions.append(f"... and {len(self._actions) - 5} more actions")
        
        return "; ".join(key_actions)
    
    def _create_action(
        self,
        action_type: ActionType,
        target: Optional[ElementTarget] = None,
        parameters: Optional[Dict] = None,
        capture_screenshot: bool = True,
    ) -> RecordedAction:
        """Create and record an action"""
        self._action_counter += 1
        current_time = time.time()
        
        # Calculate duration since last action
        duration = (current_time - self._last_action_time) * 1000
        self._last_action_time = current_time
        
        # Capture screenshot
        screenshot_path = None
        if capture_screenshot:
            try:
                img = self._capture_screen()
                screenshot_path = str(
                    self.save_dir / "screenshots" / f"action_{self._action_counter}.jpg"
                )
                img.save(screenshot_path, "JPEG", quality=70)
            except:
                pass
        
        action = RecordedAction(
            action_id=self._action_counter,
            action_type=action_type,
            timestamp=current_time,
            target=target,
            parameters=parameters or {},
            screenshot_path=screenshot_path,
            duration_ms=duration,
        )
        
        if self._recording:
            self._actions.append(action)
        
        return action
    
    def record_click(
        self,
        x: int,
        y: int,
        description: Optional[str] = None,
        element_text: Optional[str] = None,
    ) -> RecordedAction:
        """Record a click action"""
        # Auto-detect element if description not provided
        if description is None:
            description = self._describe_element_at(x, y)
        
        target = ElementTarget(
            selector_type=ElementSelector.COORDINATES if element_text is None else ElementSelector.TEXT,
            selector_value=element_text or (x, y),
            description=description,
            coordinates=(x, y),
        )
        
        return self._create_action(ActionType.CLICK, target)
    
    def record_double_click(
        self,
        x: int,
        y: int,
        description: Optional[str] = None,
    ) -> RecordedAction:
        """Record a double-click action"""
        if description is None:
            description = self._describe_element_at(x, y)
        
        target = ElementTarget(
            selector_type=ElementSelector.COORDINATES,
            selector_value=(x, y),
            description=description,
            coordinates=(x, y),
        )
        
        return self._create_action(ActionType.DOUBLE_CLICK, target)
    
    def record_type(
        self,
        text: str,
        target_description: str = "text field",
        is_password: bool = False,
    ) -> RecordedAction:
        """Record a typing action"""
        target = ElementTarget(
            selector_type=ElementSelector.DESCRIPTION,
            selector_value=target_description,
            description=target_description,
        )
        
        # Mask password in recording
        display_text = "****" if is_password else text
        
        return self._create_action(
            ActionType.TYPE,
            target,
            {"text": text, "display_text": display_text, "is_password": is_password}
        )
    
    def record_hotkey(self, keys: List[str]) -> RecordedAction:
        """Record a hotkey combination"""
        return self._create_action(
            ActionType.HOTKEY,
            parameters={"keys": keys}
        )
    
    def record_scroll(
        self,
        dx: int = 0,
        dy: int = 0,
        x: Optional[int] = None,
        y: Optional[int] = None,
    ) -> RecordedAction:
        """Record a scroll action"""
        target = None
        if x is not None and y is not None:
            target = ElementTarget(
                selector_type=ElementSelector.COORDINATES,
                selector_value=(x, y),
                description="scroll area",
                coordinates=(x, y),
            )
        
        return self._create_action(
            ActionType.SCROLL,
            target,
            {"dx": dx, "dy": dy}
        )
    
    def record_navigate(self, url: str) -> RecordedAction:
        """Record a navigation action"""
        return self._create_action(
            ActionType.NAVIGATE,
            parameters={"url": url}
        )
    
    def record_wait(self, duration_ms: int) -> RecordedAction:
        """Record a wait action"""
        return self._create_action(
            ActionType.WAIT,
            parameters={"duration_ms": duration_ms},
            capture_screenshot=False
        )
    
    def _describe_element_at(self, x: int, y: int) -> str:
        """Use VLM to describe element at coordinates"""
        try:
            img = self._capture_screen()
            vlm = self._get_vlm()
            
            # Draw marker at click position
            from PIL import ImageDraw
            marked = img.copy()
            draw = ImageDraw.Draw(marked)
            draw.ellipse([x-10, y-10, x+10, y+10], outline="red", width=3)
            
            result = vlm.query(
                marked,
                "What UI element is at the red circle? Give a brief description (e.g., 'Login button', 'Email input field')."
            )
            return result.answer or result.text or "element"
        except:
            return "element"
    
    def is_recording(self) -> bool:
        """Check if currently recording"""
        return self._recording
    
    def get_action_count(self) -> int:
        """Get current action count"""
        return len(self._actions)


# =============================================================================
# SCREEN ACTION RECOGNIZER
# =============================================================================

class ScreenActionRecognizer:
    """
    Recognize user actions from screen changes using VLM.
    
    Example:
        recognizer = ScreenActionRecognizer()
        
        # Recognize what happened between two frames
        action = recognizer.recognize(before_frame, after_frame)
        print(f"Action: {action.action_type} on {action.target.description}")
    """
    
    def __init__(self):
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def recognize(
        self,
        before: Image.Image,
        after: Image.Image,
    ) -> Optional[RecordedAction]:
        """
        Recognize what action occurred between two frames.
        """
        vlm = self._get_vlm()
        
        # First check if there are changes
        from ..temporal import compare_frames
        diff = compare_frames(before, after)
        
        if diff.change_percentage < 0.5:
            return None  # No significant change
        
        # Ask VLM to identify the action
        prompt = """Compare these two screen states. What user action occurred?
        
Identify:
1. ACTION TYPE: click, type, scroll, navigate, or other
2. TARGET: What element was interacted with
3. POSITION: Approximate position (if click)
4. DETAILS: Any text entered or other details

Format your response as:
ACTION: [type]
TARGET: [description]
POSITION: [x]%, [y]% (if applicable)
DETAILS: [any additional info]"""
        
        result = vlm.query(after, prompt)
        text = result.answer or result.text
        
        # Parse response
        action_type = self._parse_action_type(text)
        target_desc = self._parse_field(text, "TARGET")
        position = self._parse_position(text)
        details = self._parse_field(text, "DETAILS")
        
        if action_type is None:
            return None
        
        target = ElementTarget(
            selector_type=ElementSelector.DESCRIPTION,
            selector_value=target_desc,
            description=target_desc,
            coordinates=position,
            confidence=0.7,
        )
        
        params = {}
        if action_type == ActionType.TYPE and details:
            params["text"] = details
        
        return RecordedAction(
            action_id=0,
            action_type=action_type,
            timestamp=time.time(),
            target=target,
            parameters=params,
        )
    
    def _parse_action_type(self, text: str) -> Optional[ActionType]:
        """Parse action type from text"""
        text_lower = text.lower()
        
        if "click" in text_lower:
            if "double" in text_lower:
                return ActionType.DOUBLE_CLICK
            elif "right" in text_lower:
                return ActionType.RIGHT_CLICK
            return ActionType.CLICK
        elif "type" in text_lower or "enter" in text_lower:
            return ActionType.TYPE
        elif "scroll" in text_lower:
            return ActionType.SCROLL
        elif "navigate" in text_lower or "go to" in text_lower:
            return ActionType.NAVIGATE
        elif "key" in text_lower or "press" in text_lower:
            return ActionType.HOTKEY
        
        return None
    
    def _parse_field(self, text: str, field: str) -> str:
        """Parse a field from response"""
        pattern = rf"{field}:\s*(.+?)(?:\n|$)"
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""
    
    def _parse_position(self, text: str) -> Optional[Tuple[int, int]]:
        """Parse position from text"""
        pattern = r"POSITION:\s*(\d+(?:\.\d+)?)\s*%,?\s*(\d+(?:\.\d+)?)\s*%"
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            x_pct = float(match.group(1))
            y_pct = float(match.group(2))
            # Assume 1920x1080 for percentage conversion
            return (int(x_pct * 19.2), int(y_pct * 10.8))
        return None


# =============================================================================
# AUTOMATION GENERATOR
# =============================================================================

class AutomationGenerator:
    """
    Generate automation scripts from recorded workflows.
    
    Example:
        generator = AutomationGenerator()
        
        # Generate Python script
        script = generator.generate(workflow, ExportFormat.PYAUTOGUI)
        
        # Save to file
        generator.save(script, "login_automation.py")
    """
    
    def generate(
        self,
        workflow: RecordedWorkflow,
        export_format: ExportFormat,
    ) -> str:
        """Generate automation script in specified format"""
        if export_format == ExportFormat.PYAUTOGUI:
            return self._generate_pyautogui(workflow)
        elif export_format == ExportFormat.PYTHON:
            return self._generate_python(workflow)
        elif export_format == ExportFormat.PLAYWRIGHT:
            return self._generate_playwright(workflow)
        elif export_format == ExportFormat.SELENIUM:
            return self._generate_selenium(workflow)
        elif export_format == ExportFormat.NATURAL_LANGUAGE:
            return workflow.to_natural_language()
        elif export_format == ExportFormat.JSON:
            return json.dumps(workflow.to_dict(), indent=2)
        else:
            return self._generate_python(workflow)
    
    def _generate_pyautogui(self, workflow: RecordedWorkflow) -> str:
        """Generate PyAutoGUI script"""
        lines = [
            '"""',
            f"Automated Workflow: {workflow.name}",
            f"Generated: {datetime.now().isoformat()}",
            f"Actions: {len(workflow.actions)}",
            '"""',
            "",
            "import pyautogui",
            "import time",
            "",
            "# Settings",
            "pyautogui.PAUSE = 0.5",
            "pyautogui.FAILSAFE = True",
            "",
            f"def {self._to_function_name(workflow.name)}():",
            f'    """',
            f'    {workflow.description}',
            f'    """',
        ]
        
        for action in workflow.actions:
            lines.extend(self._action_to_pyautogui(action))
        
        lines.extend([
            "",
            "if __name__ == '__main__':",
            f"    {self._to_function_name(workflow.name)}()",
        ])
        
        return "\n".join(lines)
    
    def _action_to_pyautogui(self, action: RecordedAction) -> List[str]:
        """Convert action to PyAutoGUI code"""
        indent = "    "
        lines = []
        
        # Add comment
        lines.append(f"{indent}# {action.to_natural_language()}")
        
        if action.action_type == ActionType.CLICK:
            if action.target and action.target.coordinates:
                x, y = action.target.coordinates
                lines.append(f"{indent}pyautogui.click({x}, {y})")
        
        elif action.action_type == ActionType.DOUBLE_CLICK:
            if action.target and action.target.coordinates:
                x, y = action.target.coordinates
                lines.append(f"{indent}pyautogui.doubleClick({x}, {y})")
        
        elif action.action_type == ActionType.TYPE:
            text = action.parameters.get("text", "")
            is_password = action.parameters.get("is_password", False)
            if is_password:
                lines.append(f'{indent}pyautogui.typewrite("YOUR_PASSWORD", interval=0.05)')
            else:
                lines.append(f'{indent}pyautogui.typewrite("{text}", interval=0.02)')
        
        elif action.action_type == ActionType.HOTKEY:
            keys = action.parameters.get("keys", [])
            keys_str = ', '.join(f'"{k}"' for k in keys)
            lines.append(f"{indent}pyautogui.hotkey({keys_str})")
        
        elif action.action_type == ActionType.SCROLL:
            dy = action.parameters.get("dy", 0)
            if action.target and action.target.coordinates:
                x, y = action.target.coordinates
                lines.append(f"{indent}pyautogui.scroll({-dy // 100}, x={x}, y={y})")
            else:
                lines.append(f"{indent}pyautogui.scroll({-dy // 100})")
        
        elif action.action_type == ActionType.WAIT:
            duration = action.parameters.get("duration_ms", 1000) / 1000
            lines.append(f"{indent}time.sleep({duration})")
        
        lines.append("")
        return lines
    
    def _generate_python(self, workflow: RecordedWorkflow) -> str:
        """Generate clean Python pseudocode"""
        lines = [
            '"""',
            f"Workflow: {workflow.name}",
            f"Description: {workflow.description}",
            '"""',
            "",
        ]
        
        for i, action in enumerate(workflow.actions, 1):
            lines.append(f"# Step {i}: {action.to_natural_language()}")
            
            if action.action_type == ActionType.CLICK:
                desc = action.target.description if action.target else "element"
                lines.append(f'click("{desc}")')
            elif action.action_type == ActionType.TYPE:
                text = action.parameters.get("display_text", action.parameters.get("text", ""))
                lines.append(f'type_text("{text}")')
            elif action.action_type == ActionType.HOTKEY:
                keys = action.parameters.get("keys", [])
                lines.append(f'press_keys({keys})')
            elif action.action_type == ActionType.WAIT:
                ms = action.parameters.get("duration_ms", 1000)
                lines.append(f'wait({ms}ms)')
            
            lines.append("")
        
        return "\n".join(lines)
    
    def _generate_playwright(self, workflow: RecordedWorkflow) -> str:
        """Generate Playwright script"""
        lines = [
            "// Playwright Automation Script",
            f"// Workflow: {workflow.name}",
            "",
            "const { chromium } = require('playwright');",
            "",
            "(async () => {",
            "  const browser = await chromium.launch({ headless: false });",
            "  const page = await browser.newPage();",
            "",
        ]
        
        for action in workflow.actions:
            if action.action_type == ActionType.NAVIGATE:
                url = action.parameters.get("url", "")
                lines.append(f"  await page.goto('{url}');")
            elif action.action_type == ActionType.CLICK:
                desc = action.target.description if action.target else "button"
                lines.append(f"  // Click on: {desc}")
                lines.append(f"  await page.click('text={desc}');")
            elif action.action_type == ActionType.TYPE:
                text = action.parameters.get("text", "")
                lines.append(f"  await page.keyboard.type('{text}');")
            elif action.action_type == ActionType.WAIT:
                ms = action.parameters.get("duration_ms", 1000)
                lines.append(f"  await page.waitForTimeout({ms});")
        
        lines.extend([
            "",
            "  await browser.close();",
            "})();",
        ])
        
        return "\n".join(lines)
    
    def _generate_selenium(self, workflow: RecordedWorkflow) -> str:
        """Generate Selenium script"""
        lines = [
            "# Selenium Automation Script",
            f"# Workflow: {workflow.name}",
            "",
            "from selenium import webdriver",
            "from selenium.webdriver.common.by import By",
            "from selenium.webdriver.common.keys import Keys",
            "from selenium.webdriver.support.ui import WebDriverWait",
            "from selenium.webdriver.support import expected_conditions as EC",
            "import time",
            "",
            "driver = webdriver.Chrome()",
            "",
        ]
        
        for action in workflow.actions:
            desc = action.target.description if action.target else "element"
            
            if action.action_type == ActionType.NAVIGATE:
                url = action.parameters.get("url", "")
                lines.append(f'driver.get("{url}")')
            elif action.action_type == ActionType.CLICK:
                lines.append(f'# Click: {desc}')
                lines.append(f'# element = driver.find_element(By.XPATH, "//button[contains(text(), \\"{desc}\\")]")')
                lines.append(f'# element.click()')
            elif action.action_type == ActionType.TYPE:
                text = action.parameters.get("text", "")
                lines.append(f'# Type into: {desc}')
                lines.append(f'# element.send_keys("{text}")')
            elif action.action_type == ActionType.WAIT:
                ms = action.parameters.get("duration_ms", 1000)
                lines.append(f"time.sleep({ms / 1000})")
            
            lines.append("")
        
        lines.append("driver.quit()")
        
        return "\n".join(lines)
    
    def _to_function_name(self, name: str) -> str:
        """Convert name to valid Python function name"""
        # Replace spaces and hyphens with underscores
        result = re.sub(r'[\s\-]+', '_', name.lower())
        # Remove non-alphanumeric characters
        result = re.sub(r'[^a-z0-9_]', '', result)
        # Ensure starts with letter
        if result and result[0].isdigit():
            result = 'workflow_' + result
        return result or 'workflow'
    
    def save(self, script: str, path: str):
        """Save script to file"""
        with open(path, 'w') as f:
            f.write(script)


# =============================================================================
# WORKFLOW MANAGER
# =============================================================================

class WorkflowManager:
    """
    High-level workflow management.
    
    Example:
        manager = WorkflowManager()
        
        # Record workflow
        manager.start_recording("Login Flow")
        # ... actions happen ...
        workflow = manager.stop_recording()
        
        # Export
        script = manager.export(workflow, "pyautogui")
        
        # Save
        manager.save_workflow(workflow)
        
        # Load and list
        workflows = manager.list_workflows()
    """
    
    def __init__(self, workspace: Optional[Path] = None):
        self.workspace = Path(workspace) if workspace else Path.home() / ".cache" / "viseon" / "workflows"
        self.workspace.mkdir(parents=True, exist_ok=True)
        
        self.recorder = ActionRecorder(self.workspace)
        self.recognizer = ScreenActionRecognizer()
        self.generator = AutomationGenerator()
    
    def start_recording(self, name: str, description: str = ""):
        """Start recording"""
        self.recorder.start(name, description)
    
    def stop_recording(self) -> Optional[RecordedWorkflow]:
        """Stop recording"""
        return self.recorder.stop()
    
    def is_recording(self) -> bool:
        """Check if recording"""
        return self.recorder.is_recording()
    
    def record_click(self, x: int, y: int, description: str = None):
        """Record a click"""
        self.recorder.record_click(x, y, description)
    
    def record_type(self, text: str, target: str = "field"):
        """Record typing"""
        self.recorder.record_type(text, target)
    
    def record_hotkey(self, keys: List[str]):
        """Record hotkey"""
        self.recorder.record_hotkey(keys)
    
    def recognize_action(
        self,
        before: Image.Image,
        after: Image.Image,
    ) -> Optional[RecordedAction]:
        """Recognize action from screen change"""
        return self.recognizer.recognize(before, after)
    
    def export(
        self,
        workflow: RecordedWorkflow,
        format_name: str,
    ) -> str:
        """Export workflow to script"""
        export_format = ExportFormat(format_name.lower())
        return self.generator.generate(workflow, export_format)
    
    def save_workflow(self, workflow: RecordedWorkflow) -> str:
        """Save workflow to disk"""
        path = self.workspace / f"{workflow.workflow_id}.json"
        with open(path, 'w') as f:
            json.dump(workflow.to_dict(), f, indent=2)
        return str(path)
    
    def load_workflow(self, workflow_id: str) -> Optional[RecordedWorkflow]:
        """Load workflow from disk"""
        path = self.workspace / f"{workflow_id}.json"
        if not path.exists():
            return None
        
        with open(path, 'r') as f:
            data = json.load(f)
        
        actions = [
            RecordedAction(
                action_id=a["action_id"],
                action_type=ActionType(a["type"]),
                timestamp=a["timestamp"],
                target=ElementTarget(
                    selector_type=ElementSelector(a["target"]["selector_type"]),
                    selector_value=a["target"]["selector_value"],
                    description=a["target"]["description"],
                    coordinates=tuple(a["target"]["coordinates"]) if a["target"]["coordinates"] else None,
                ) if a.get("target") else None,
                parameters=a.get("parameters", {}),
                duration_ms=a.get("duration_ms", 0),
                success=a.get("success", True),
            )
            for a in data.get("actions", [])
        ]
        
        return RecordedWorkflow(
            workflow_id=data["workflow_id"],
            name=data["name"],
            description=data.get("description", ""),
            created_at=datetime.fromisoformat(data["created_at"]).timestamp(),
            actions=actions,
            total_duration_ms=data["total_duration_ms"],
            success_rate=data.get("success_rate", 1.0),
            tags=data.get("tags", []),
        )
    
    def list_workflows(self) -> List[Dict[str, Any]]:
        """List all saved workflows"""
        workflows = []
        for path in self.workspace.glob("wf_*.json"):
            try:
                with open(path) as f:
                    data = json.load(f)
                workflows.append({
                    "id": data["workflow_id"],
                    "name": data["name"],
                    "action_count": data.get("action_count", len(data.get("actions", []))),
                    "created_at": data["created_at"],
                })
            except:
                pass
        return workflows


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

AUTOMATION_TOOLS = [
    {
        "name": "start_action_recording",
        "description": "Start recording user actions for workflow automation.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name for this workflow"
                },
                "description": {
                    "type": "string",
                    "description": "Description of what this workflow does"
                }
            },
            "required": ["name"]
        }
    },
    {
        "name": "stop_action_recording",
        "description": "Stop recording and save the workflow.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "record_action",
        "description": "Manually record an action in the current workflow.",
        "parameters": {
            "type": "object",
            "properties": {
                "action_type": {
                    "type": "string",
                    "enum": ["click", "type", "scroll", "hotkey"],
                    "description": "Type of action"
                },
                "x": {"type": "integer", "description": "X coordinate (for click)"},
                "y": {"type": "integer", "description": "Y coordinate (for click)"},
                "text": {"type": "string", "description": "Text (for type)"},
                "keys": {"type": "array", "items": {"type": "string"}, "description": "Keys (for hotkey)"}
            },
            "required": ["action_type"]
        }
    },
    {
        "name": "recognize_user_action",
        "description": "Recognize what action the user performed by comparing before/after screenshots.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "generate_automation_script",
        "description": "Generate an automation script from a recorded workflow.",
        "parameters": {
            "type": "object",
            "properties": {
                "workflow_id": {
                    "type": "string",
                    "description": "ID of the workflow to export"
                },
                "format": {
                    "type": "string",
                    "enum": ["pyautogui", "python", "playwright", "selenium", "natural_language", "json"],
                    "description": "Export format",
                    "default": "pyautogui"
                }
            },
            "required": ["workflow_id"]
        }
    },
    {
        "name": "list_recorded_workflows",
        "description": "List all saved workflows available for replay or export.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "describe_workflow",
        "description": "Get a natural language description of a recorded workflow.",
        "parameters": {
            "type": "object",
            "properties": {
                "workflow_id": {
                    "type": "string",
                    "description": "Workflow to describe"
                }
            },
            "required": ["workflow_id"]
        }
    },
]


def get_automation_tool_definitions() -> List[Dict]:
    """Get automation tool definitions"""
    return AUTOMATION_TOOLS


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_workflow_manager: Optional[WorkflowManager] = None


def get_workflow_manager() -> WorkflowManager:
    global _workflow_manager
    if _workflow_manager is None:
        _workflow_manager = WorkflowManager()
    return _workflow_manager


def start_action_recording(name: str, description: str = ""):
    """Start recording actions"""
    get_workflow_manager().start_recording(name, description)


def stop_action_recording() -> Optional[RecordedWorkflow]:
    """Stop recording"""
    return get_workflow_manager().stop_recording()


def record_click(x: int, y: int, description: str = None):
    """Record a click"""
    get_workflow_manager().record_click(x, y, description)


def record_type(text: str, target: str = "field"):
    """Record typing"""
    get_workflow_manager().record_type(text, target)


def generate_script(workflow: RecordedWorkflow, format: str = "pyautogui") -> str:
    """Generate automation script"""
    return get_workflow_manager().export(workflow, format)
