"""
Accessibility Tree Generation

Creates structured UI hierarchy from pixels for reliable element targeting.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class ElementRole(Enum):
    """Semantic roles for UI elements"""
    BUTTON = "button"
    LINK = "link"
    TEXT_INPUT = "text_input"
    CHECKBOX = "checkbox"
    RADIO = "radio"
    DROPDOWN = "dropdown"
    MENU = "menu"
    MENU_ITEM = "menu_item"
    TAB = "tab"
    DIALOG = "dialog"
    ALERT = "alert"
    IMAGE = "image"
    ICON = "icon"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    LIST_ITEM = "list_item"
    TABLE = "table"
    NAVIGATION = "navigation"
    MAIN = "main"
    SIDEBAR = "sidebar"
    HEADER = "header"
    FOOTER = "footer"
    UNKNOWN = "unknown"


class ElementState(Enum):
    """UI element states"""
    ENABLED = "enabled"
    DISABLED = "disabled"
    FOCUSED = "focused"
    SELECTED = "selected"
    CHECKED = "checked"
    EXPANDED = "expanded"
    COLLAPSED = "collapsed"
    HIDDEN = "hidden"
    LOADING = "loading"


@dataclass
class UIElement:
    """A UI element in the accessibility tree"""
    id: str
    role: ElementRole
    name: Optional[str]  # Accessible name
    description: Optional[str]
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    states: List[ElementState] = field(default_factory=list)
    children: List["UIElement"] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def center(self) -> Tuple[int, int]:
        x, y, w, h = self.bbox
        return (x + w // 2, y + h // 2)
    
    @property
    def is_interactive(self) -> bool:
        interactive_roles = {
            ElementRole.BUTTON, ElementRole.LINK, ElementRole.TEXT_INPUT,
            ElementRole.CHECKBOX, ElementRole.RADIO, ElementRole.DROPDOWN,
            ElementRole.MENU_ITEM, ElementRole.TAB,
        }
        return self.role in interactive_roles
    
    @property
    def is_enabled(self) -> bool:
        return ElementState.DISABLED not in self.states
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "role": self.role.value,
            "name": self.name,
            "description": self.description,
            "bbox": self.bbox,
            "center": self.center,
            "states": [s.value for s in self.states],
            "is_interactive": self.is_interactive,
            "children_count": len(self.children),
        }


@dataclass
class AccessibilityTree:
    """Complete accessibility tree for a screen"""
    root: UIElement
    all_elements: List[UIElement]
    screen_size: Tuple[int, int]
    build_time_ms: float
    
    def find_by_role(self, role: ElementRole) -> List[UIElement]:
        """Find all elements with a specific role"""
        return [e for e in self.all_elements if e.role == role]
    
    def find_by_name(self, name: str, partial: bool = True) -> List[UIElement]:
        """Find elements by accessible name"""
        if partial:
            return [e for e in self.all_elements if e.name and name.lower() in e.name.lower()]
        return [e for e in self.all_elements if e.name and e.name.lower() == name.lower()]
    
    def get_interactive(self) -> List[UIElement]:
        """Get all interactive elements"""
        return [e for e in self.all_elements if e.is_interactive and e.is_enabled]
    
    def get_focusable(self) -> List[UIElement]:
        """Get all focusable elements"""
        return self.get_interactive()
    
    def to_dict(self) -> Dict:
        return {
            "screen_size": self.screen_size,
            "element_count": len(self.all_elements),
            "interactive_count": len(self.get_interactive()),
            "build_time_ms": self.build_time_ms,
            "elements": [e.to_dict() for e in self.all_elements],
        }


class AccessibilityBuilder:
    """
    Builds accessibility tree from screen images.
    
    Example:
        builder = AccessibilityBuilder()
        tree = builder.build(screenshot)
        
        # Find all buttons
        buttons = tree.find_by_role(ElementRole.BUTTON)
        
        # Find specific element
        submit = tree.find_by_name("submit")[0]
        print(submit.center)  # Click coordinates
    """
    
    def __init__(self):
        self._vlm = None
        self._element_counter = 0
    
    def _get_vlm(self):
        """Get VLM"""
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def build(
        self,
        image: Image.Image,
        detailed: bool = True,
    ) -> AccessibilityTree:
        """
        Build accessibility tree from image.
        
        Args:
            image: Screen image
            detailed: Whether to do detailed analysis
            
        Returns:
            AccessibilityTree
        """
        import time
        start = time.time()
        
        vlm = self._get_vlm()
        elements = []
        self._element_counter = 0
        
        # Get overall structure
        structure_result = vlm.query(
            image,
            """Analyze the UI structure. Identify:
1. Header/navigation regions
2. Main content area 
3. Sidebars
4. Footer
5. Any dialogs/popups

For each, describe its approximate position (top/bottom/left/right/center)."""
        )
        
        # Get interactive elements
        elements_result = vlm.query(
            image,
            """List ALL interactive elements on screen:
For each element, provide:
- Type (button/link/input/checkbox/dropdown/etc)
- Label or text
- Position as percentage from top-left (x%, y%)

Format: TYPE | LABEL | X% | Y%"""
        )
        
        # Parse elements
        elements = self._parse_elements(elements_result.answer or elements_result.text, image.size)
        
        # Create root
        root = UIElement(
            id="root",
            role=ElementRole.MAIN,
            name="Main Window",
            description=structure_result.answer or structure_result.text,
            bbox=(0, 0, image.width, image.height),
            children=elements,
        )
        
        build_time = (time.time() - start) * 1000
        
        return AccessibilityTree(
            root=root,
            all_elements=elements,
            screen_size=(image.width, image.height),
            build_time_ms=build_time,
        )
    
    def _parse_elements(
        self,
        text: str,
        size: Tuple[int, int],
    ) -> List[UIElement]:
        """Parse elements from VLM output"""
        elements = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # Try to parse "TYPE | LABEL | X% | Y%" format
            parts = [p.strip() for p in line.split('|')]
            if len(parts) >= 2:
                element = self._create_element(parts, size)
                if element:
                    elements.append(element)
            else:
                # Try to extract from natural language
                element = self._parse_natural(line, size)
                if element:
                    elements.append(element)
        
        return elements
    
    def _create_element(
        self,
        parts: List[str],
        size: Tuple[int, int],
    ) -> Optional[UIElement]:
        """Create element from parsed parts"""
        if len(parts) < 2:
            return None
        
        type_str = parts[0].lower()
        label = parts[1]
        
        # Determine role
        role = ElementRole.UNKNOWN
        role_map = {
            'button': ElementRole.BUTTON,
            'link': ElementRole.LINK,
            'input': ElementRole.TEXT_INPUT,
            'text': ElementRole.TEXT_INPUT,
            'checkbox': ElementRole.CHECKBOX,
            'dropdown': ElementRole.DROPDOWN,
            'select': ElementRole.DROPDOWN,
            'menu': ElementRole.MENU,
            'tab': ElementRole.TAB,
            'icon': ElementRole.ICON,
            'image': ElementRole.IMAGE,
        }
        for key, r in role_map.items():
            if key in type_str:
                role = r
                break
        
        # Parse position if available
        x_pct, y_pct = 50, 50  # Default center
        if len(parts) >= 4:
            try:
                x_pct = float(parts[2].replace('%', ''))
                y_pct = float(parts[3].replace('%', ''))
            except:
                pass
        
        # Convert to pixels
        x = int((x_pct / 100) * size[0])
        y = int((y_pct / 100) * size[1])
        
        # Estimate bbox (rough)
        w, h = 100, 30
        if role == ElementRole.BUTTON:
            w, h = 80, 35
        elif role == ElementRole.ICON:
            w, h = 24, 24
        elif role == ElementRole.TEXT_INPUT:
            w, h = 200, 30
        
        self._element_counter += 1
        
        return UIElement(
            id=f"element_{self._element_counter}",
            role=role,
            name=label,
            description=None,
            bbox=(x - w // 2, y - h // 2, w, h),
            states=[ElementState.ENABLED],
        )
    
    def _parse_natural(
        self,
        text: str,
        size: Tuple[int, int],
    ) -> Optional[UIElement]:
        """Parse element from natural language description"""
        text_lower = text.lower()
        
        # Detect type
        role = ElementRole.UNKNOWN
        if 'button' in text_lower:
            role = ElementRole.BUTTON
        elif 'link' in text_lower:
            role = ElementRole.LINK
        elif 'input' in text_lower or 'field' in text_lower or 'text box' in text_lower:
            role = ElementRole.TEXT_INPUT
        elif 'checkbox' in text_lower:
            role = ElementRole.CHECKBOX
        elif 'icon' in text_lower:
            role = ElementRole.ICON
        
        if role == ElementRole.UNKNOWN:
            return None
        
        self._element_counter += 1
        
        return UIElement(
            id=f"element_{self._element_counter}",
            role=role,
            name=text[:50],
            description=text,
            bbox=(size[0] // 2, size[1] // 2, 80, 30),
            states=[ElementState.ENABLED],
        )


# =============================================================================
# ACCESSIBILITY TOOLS
# =============================================================================

ACCESSIBILITY_TOOLS = [
    {
        "name": "get_ui_structure",
        "description": "Get the complete UI accessibility tree with all elements and their roles.",
        "parameters": {
            "type": "object",
            "properties": {
                "detailed": {
                    "type": "boolean",
                    "description": "Include detailed analysis",
                    "default": True
                }
            },
            "required": []
        }
    },
    {
        "name": "find_by_role",
        "description": "Find all UI elements of a specific type (button, link, input, etc).",
        "parameters": {
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "enum": ["button", "link", "text_input", "checkbox", "dropdown", "icon", "menu"],
                    "description": "Element type to find"
                }
            },
            "required": ["role"]
        }
    },
    {
        "name": "get_element_state",
        "description": "Get the state of a specific element (enabled, disabled, focused, etc).",
        "parameters": {
            "type": "object",
            "properties": {
                "element_name": {
                    "type": "string",
                    "description": "Name or description of element"
                }
            },
            "required": ["element_name"]
        }
    },
    {
        "name": "get_focusable",
        "description": "Get all interactive/focusable elements on screen.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
]


def get_accessibility_tool_definitions() -> List[Dict]:
    """Get accessibility tool definitions"""
    return ACCESSIBILITY_TOOLS


# Global builder
_builder: Optional[AccessibilityBuilder] = None


def get_builder() -> AccessibilityBuilder:
    """Get or create builder"""
    global _builder
    if _builder is None:
        _builder = AccessibilityBuilder()
    return _builder


def build_tree(image: Image.Image) -> AccessibilityTree:
    """Quick tree building"""
    return get_builder().build(image)
