"""
Multi-Monitor Support

Handle multiple displays seamlessly for the desktop agent.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class DisplayInfo:
    """Information about a display"""
    id: int
    name: str
    width: int
    height: int
    left: int  # Global X position
    top: int   # Global Y position
    is_primary: bool
    scale_factor: float = 1.0
    
    @property
    def right(self) -> int:
        return self.left + self.width
    
    @property
    def bottom(self) -> int:
        return self.top + self.height
    
    @property
    def center(self) -> Tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)
    
    def contains(self, x: int, y: int) -> bool:
        """Check if global coordinates are on this display"""
        return (self.left <= x < self.right and 
                self.top <= y < self.bottom)
    
    def to_local(self, x: int, y: int) -> Tuple[int, int]:
        """Convert global to local coordinates"""
        return (x - self.left, y - self.top)
    
    def to_global(self, x: int, y: int) -> Tuple[int, int]:
        """Convert local to global coordinates"""
        return (x + self.left, y + self.top)
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "resolution": f"{self.width}x{self.height}",
            "position": {"left": self.left, "top": self.top},
            "is_primary": self.is_primary,
        }


class DisplayManager:
    """
    Manages multiple displays for screen operations.
    
    Example:
        manager = DisplayManager()
        
        # List all displays
        displays = manager.list_displays()
        for d in displays:
            print(f"{d.name}: {d.width}x{d.height}")
        
        # Capture specific display
        image = manager.capture(display_id=1)
        
        # Find display containing point
        display = manager.get_display_at(2000, 500)
    """
    
    def __init__(self):
        self._displays: Optional[List[DisplayInfo]] = None
    
    def _get_mss(self):
        """Get mss for screen capture"""
        try:
            import mss
            return mss.mss()
        except ImportError:
            raise ImportError("Multi-monitor support requires: pip install mss")
    
    def list_displays(self, refresh: bool = False) -> List[DisplayInfo]:
        """
        List all connected displays.
        
        Args:
            refresh: Force refresh display info
            
        Returns:
            List of DisplayInfo
        """
        if self._displays is not None and not refresh:
            return self._displays
        
        sct = self._get_mss()
        displays = []
        
        # Skip first monitor (combined virtual screen)
        for i, mon in enumerate(sct.monitors[1:], start=0):
            displays.append(DisplayInfo(
                id=i,
                name=f"Display {i + 1}",
                width=mon["width"],
                height=mon["height"],
                left=mon["left"],
                top=mon["top"],
                is_primary=(i == 0),
            ))
        
        sct.close()
        self._displays = displays
        return displays
    
    def get_primary(self) -> Optional[DisplayInfo]:
        """Get primary display"""
        displays = self.list_displays()
        for d in displays:
            if d.is_primary:
                return d
        return displays[0] if displays else None
    
    def get_display(self, display_id: int) -> Optional[DisplayInfo]:
        """Get display by ID"""
        displays = self.list_displays()
        for d in displays:
            if d.id == display_id:
                return d
        return None
    
    def get_display_at(self, x: int, y: int) -> Optional[DisplayInfo]:
        """Get display containing global coordinates"""
        for d in self.list_displays():
            if d.contains(x, y):
                return d
        return None
    
    def capture(
        self,
        display_id: Optional[int] = None,
        region: Optional[Dict[str, int]] = None,
    ) -> Image.Image:
        """
        Capture a display or region.
        
        Args:
            display_id: Display to capture (None for primary)
            region: Optional region {x, y, width, height} in global coords
            
        Returns:
            Captured image
        """
        sct = self._get_mss()
        
        if region:
            mon = {
                "left": region["x"],
                "top": region["y"],
                "width": region["width"],
                "height": region["height"],
            }
        elif display_id is not None:
            display = self.get_display(display_id)
            if display is None:
                raise ValueError(f"Display {display_id} not found")
            mon = {
                "left": display.left,
                "top": display.top,
                "width": display.width,
                "height": display.height,
            }
        else:
            # Primary display
            primary = self.get_primary()
            if primary:
                mon = {
                    "left": primary.left,
                    "top": primary.top,
                    "width": primary.width,
                    "height": primary.height,
                }
            else:
                mon = sct.monitors[1]  # Fallback
        
        screenshot = sct.grab(mon)
        image = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        sct.close()
        
        return image
    
    def capture_all(self) -> Image.Image:
        """Capture all displays as one image"""
        sct = self._get_mss()
        # monitors[0] is the combined virtual screen
        screenshot = sct.grab(sct.monitors[0])
        image = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        sct.close()
        return image
    
    def global_to_local(
        self,
        x: int,
        y: int,
    ) -> Tuple[int, DisplayInfo]:
        """
        Convert global coordinates to local display coordinates.
        
        Returns:
            ((local_x, local_y), display)
        """
        display = self.get_display_at(x, y)
        if display is None:
            # Return primary with same coords
            display = self.get_primary()
            return ((x, y), display)
        
        local = display.to_local(x, y)
        return (local, display)
    
    def find_on_display(
        self,
        display_id: int,
        element_description: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Find element on a specific display.
        
        Returns coordinates in both local and global space.
        """
        display = self.get_display(display_id)
        if display is None:
            return None
        
        # Capture display
        image = self.capture(display_id)
        
        # Use VLM to find element
        from ..tools.implementations import get_model_manager
        vlm = get_model_manager().get_vlm()
        
        result = vlm.query(
            image,
            f"Find '{element_description}' on this screen. Give position as percentage from top-left."
        )
        
        text = result.answer or result.text
        
        # Parse position
        import re
        match = re.search(r'(\d+(?:\.\d+)?)\s*%.*?(\d+(?:\.\d+)?)\s*%', text)
        if match:
            x_pct = float(match.group(1))
            y_pct = float(match.group(2))
            
            local_x = int((x_pct / 100) * display.width)
            local_y = int((y_pct / 100) * display.height)
            global_x, global_y = display.to_global(local_x, local_y)
            
            return {
                "found": True,
                "display_id": display_id,
                "local": {"x": local_x, "y": local_y},
                "global": {"x": global_x, "y": global_y},
                "description": text,
            }
        
        return {"found": False, "description": text}


# =============================================================================
# MULTI-MONITOR TOOLS
# =============================================================================

DISPLAY_TOOLS = [
    {
        "name": "get_all_displays",
        "description": "List all connected monitors/displays with their properties.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "find_on_screen",
        "description": "Find an element on a specific display.",
        "parameters": {
            "type": "object",
            "properties": {
                "display_id": {
                    "type": "integer",
                    "description": "Display ID (0 = primary)"
                },
                "description": {
                    "type": "string",
                    "description": "Element to find"
                }
            },
            "required": ["display_id", "description"]
        }
    },
    {
        "name": "capture_display",
        "description": "Capture a specific display/monitor.",
        "parameters": {
            "type": "object",
            "properties": {
                "display_id": {
                    "type": "integer",
                    "description": "Display ID to capture",
                    "default": 0
                }
            },
            "required": []
        }
    },
]


def get_display_tool_definitions() -> List[Dict]:
    """Get display tool definitions"""
    return DISPLAY_TOOLS


# Global manager
_manager: Optional[DisplayManager] = None


def get_manager() -> DisplayManager:
    """Get or create manager"""
    global _manager
    if _manager is None:
        _manager = DisplayManager()
    return _manager


def list_displays() -> List[DisplayInfo]:
    """Quick list displays"""
    return get_manager().list_displays()


def capture_display(display_id: int = 0) -> Image.Image:
    """Quick capture"""
    return get_manager().capture(display_id)
