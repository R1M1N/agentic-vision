"""
Vision Tool Implementations

Actual implementations for all vision tools.
Uses the viseon VLM models for vision capabilities.
"""

import gc
import io
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


# =============================================================================
# SCREEN CAPTURE UTILITIES
# =============================================================================

def _capture_screen(monitor: int = 0, region: Optional[Dict] = None) -> Image.Image:
    """Capture screen using mss or PIL."""
    try:
        import mss
        
        with mss.mss() as sct:
            if monitor == -1:
                # All monitors
                mon = sct.monitors[0]
            else:
                # Specific monitor
                monitors = sct.monitors[1:]  # Skip combined monitor
                mon = monitors[monitor] if monitor < len(monitors) else monitors[0]
            
            if region:
                mon = {
                    "left": region["x"],
                    "top": region["y"],
                    "width": region["width"],
                    "height": region["height"],
                }
            
            screenshot = sct.grab(mon)
            return Image.frombytes("RGB", screenshot.size, screenshot.rgb)
    except ImportError:
        # Fallback to PIL
        try:
            from PIL import ImageGrab
            if region:
                bbox = (region["x"], region["y"], 
                        region["x"] + region["width"], 
                        region["y"] + region["height"])
                return ImageGrab.grab(bbox=bbox)
            return ImageGrab.grab()
        except Exception as e:
            raise ImportError(f"Screen capture requires mss or PIL with ImageGrab: {e}")


def _capture_window(window_title: str = "", include_frame: bool = True) -> Image.Image:
    """Capture a specific window."""
    try:
        # Try pygetwindow for cross-platform
        import pygetwindow as gw
        
        if window_title:
            windows = gw.getWindowsWithTitle(window_title)
            if not windows:
                raise ValueError(f"Window not found: {window_title}")
            window = windows[0]
        else:
            window = gw.getActiveWindow()
        
        if window:
            if include_frame:
                region = {
                    "x": window.left,
                    "y": window.top,
                    "width": window.width,
                    "height": window.height,
                }
            else:
                # Approximate content area
                region = {
                    "x": window.left + 8,
                    "y": window.top + 30,
                    "width": window.width - 16,
                    "height": window.height - 38,
                }
            return _capture_screen(region=region)
    except ImportError:
        pass
    
    # Fallback to full screen
    return _capture_screen()


def _get_screen_info() -> Dict[str, Any]:
    """Get screen information."""
    try:
        import mss
        with mss.mss() as sct:
            return {
                "monitors": len(sct.monitors) - 1,
                "primary": {
                    "width": sct.monitors[1]["width"],
                    "height": sct.monitors[1]["height"],
                },
                "all_monitors": [
                    {"width": m["width"], "height": m["height"], "left": m["left"], "top": m["top"]}
                    for m in sct.monitors[1:]
                ]
            }
    except:
        # Fallback
        return {"monitors": 1, "primary": {"width": 1920, "height": 1080}}


# =============================================================================
# MODEL MANAGER (shared model instance for efficiency)
# =============================================================================

class VisionModelManager:
    """
    Manages vision models for tool execution.
    
    Uses lazy loading and shares models between tools for efficiency.
    Designed to work alongside Qwen3, Whisper, and Kokoro.
    """
    
    def __init__(self, max_vram_gb: float = 4.0):
        """
        Initialize with limited VRAM budget.
        
        Default 4GB assumes:
        - Qwen3-4B-Thinking: ~4GB
        - Whisper: ~1GB
        - Kokoro: ~1GB
        - Vision: ~4GB
        Total: ~10GB (safe for 12GB GPU)
        """
        self.max_vram_gb = max_vram_gb
        self._current_model: Optional[str] = None
        self._model: Any = None
        self._ocr_model: Any = None
    
    def get_vlm(self) -> Any:
        """Get the main VLM model (Moondream3 for efficiency)."""
        if self._model is None:
            from ..vlm.models.moondream3 import Moondream3
            self._model = Moondream3()
            self._model.load()
            self._current_model = "moondream3"
            logger.info("Loaded Moondream3 for vision tools")
        return self._model
    
    def get_ocr(self) -> Any:
        """Get OCR model."""
        if self._ocr_model is None:
            try:
                from ..vlm.models.hunyuan_ocr import HunyuanOCR
                self._ocr_model = HunyuanOCR()
                self._ocr_model.load()
            except:
                # Fallback to VLM-based OCR
                self._ocr_model = self.get_vlm()
        return self._ocr_model
    
    def unload(self):
        """Unload all models to free VRAM."""
        if self._model:
            if hasattr(self._model, 'unload'):
                self._model.unload()
            del self._model
            self._model = None
        
        if self._ocr_model and self._ocr_model != self._model:
            if hasattr(self._ocr_model, 'unload'):
                self._ocr_model.unload()
            del self._ocr_model
            self._ocr_model = None
        
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass


# Global model manager
_model_manager: Optional[VisionModelManager] = None


def get_model_manager() -> VisionModelManager:
    """Get or create the global model manager."""
    global _model_manager
    if _model_manager is None:
        _model_manager = VisionModelManager()
    return _model_manager


# =============================================================================
# TOOL IMPLEMENTATIONS
# =============================================================================

class VisionTools:
    """
    Implementation of all vision tools.
    
    Each method corresponds to a tool in definitions.py.
    """
    
    def __init__(self, model_manager: Optional[VisionModelManager] = None):
        self.manager = model_manager or get_model_manager()
        self._last_capture: Optional[Image.Image] = None
        self._captures: Dict[str, Image.Image] = {}  # For change tracking
    
    # ==========================================================================
    # SCREEN CAPTURE
    # ==========================================================================
    
    def capture_screen(
        self,
        monitor: int = 0,
        region: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Capture screen."""
        image = _capture_screen(monitor, region)
        self._last_capture = image
        
        # Store for change detection
        capture_id = f"screen_{int(time.time())}"
        self._captures[capture_id] = image
        
        return {
            "success": True,
            "capture_id": capture_id,
            "width": image.width,
            "height": image.height,
        }
    
    def capture_window(
        self,
        window_title: str = "",
        include_frame: bool = True,
    ) -> Dict[str, Any]:
        """Capture window."""
        image = _capture_window(window_title, include_frame)
        self._last_capture = image
        
        capture_id = f"window_{int(time.time())}"
        self._captures[capture_id] = image
        
        return {
            "success": True,
            "capture_id": capture_id,
            "width": image.width,
            "height": image.height,
        }
    
    def save_screenshot(
        self,
        path: str,
        format: str = "png",
    ) -> Dict[str, Any]:
        """Save screenshot to file."""
        if self._last_capture is None:
            self.capture_screen()
        
        path = Path(path)
        self._last_capture.save(path, format=format.upper())
        
        return {
            "success": True,
            "path": str(path),
            "size": path.stat().st_size if path.exists() else 0,
        }
    
    def get_screen_info(self) -> Dict[str, Any]:
        """Get screen info."""
        return _get_screen_info()
    
    # ==========================================================================
    # SCREEN ANALYSIS
    # ==========================================================================
    
    def describe_screen(
        self,
        detail_level: str = "normal",
    ) -> Dict[str, Any]:
        """Describe screen content."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        prompts = {
            "brief": "Briefly describe what's on this screen in 1-2 sentences.",
            "normal": "Describe what's visible on this screen, including the main application and any notable UI elements.",
            "detailed": "Provide a detailed description of everything visible on this screen, including all UI elements, text, buttons, and their positions.",
        }
        
        prompt = prompts.get(detail_level, prompts["normal"])
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "description": result.answer or result.text,
            "detail_level": detail_level,
        }
    
    def identify_application(self) -> Dict[str, Any]:
        """Identify current application."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        result = vlm.query(
            self._last_capture,
            "What application or website is shown in this screenshot? Describe its current state."
        )
        
        return {
            "application": result.answer or result.text,
        }
    
    def analyze_layout(
        self,
        include_coordinates: bool = True,
    ) -> Dict[str, Any]:
        """Analyze screen layout."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        prompt = """Analyze the visual layout of this screen. Identify:
1. Main content areas
2. Navigation/menu regions
3. Sidebars or panels
4. Header/footer areas
Describe each region's position and content."""
        
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "layout": result.answer or result.text,
            "width": self._last_capture.width,
            "height": self._last_capture.height,
        }
    
    # ==========================================================================
    # GUI ELEMENT DETECTION
    # ==========================================================================
    
    def find_element(
        self,
        description: str,
        element_type: str = "any",
    ) -> Dict[str, Any]:
        """Find a UI element by description."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        type_hint = "" if element_type == "any" else f" (looking for a {element_type})"
        prompt = f"Find '{description}'{type_hint} on this screen. Provide its approximate location as [x%, y%] from top-left corner, and describe what you see there."
        
        result = vlm.query(self._last_capture, prompt)
        text = result.answer or result.text
        
        # Try to extract coordinates
        location = self._extract_location(text)
        
        return {
            "found": location is not None,
            "description": text,
            "location": location,
            "element_type": element_type,
        }
    
    def find_all_elements(
        self,
        element_type: str,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Find all elements of a type."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        type_prompts = {
            "button": "List all buttons visible on this screen with their approximate locations.",
            "text_field": "List all text input fields visible on this screen.",
            "icon": "List all icons visible on this screen.",
            "link": "List all clickable links visible on this screen.",
            "image": "List all images visible on this screen.",
            "all": "List all interactive UI elements (buttons, fields, links, icons) visible on this screen.",
        }
        
        prompt = type_prompts.get(element_type, type_prompts["all"])
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "elements": result.answer or result.text,
            "element_type": element_type,
        }
    
    def get_element_at(
        self,
        x: int,
        y: int,
    ) -> Dict[str, Any]:
        """Get element at coordinates."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        # Calculate percentage
        x_pct = (x / self._last_capture.width) * 100
        y_pct = (y / self._last_capture.height) * 100
        
        prompt = f"What UI element is located at approximately {x_pct:.0f}% from left and {y_pct:.0f}% from top of this screen? Describe it."
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "element": result.answer or result.text,
            "x": x,
            "y": y,
        }
    
    def find_clickable(
        self,
        include_icons: bool = True,
    ) -> Dict[str, Any]:
        """Find clickable elements."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        icon_text = " and icon buttons" if include_icons else ""
        prompt = f"List all clickable elements (buttons, links{icon_text}) on this screen with their approximate positions."
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "clickable_elements": result.answer or result.text,
        }
    
    def find_text_fields(
        self,
        include_search_bars: bool = True,
    ) -> Dict[str, Any]:
        """Find text input fields."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        search_text = " including search bars" if include_search_bars else ""
        prompt = f"List all text input fields{search_text} on this screen with their approximate positions and any placeholder text."
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "text_fields": result.answer or result.text,
        }
    
    # ==========================================================================
    # OCR AND TEXT
    # ==========================================================================
    
    def read_text(
        self,
        region: Optional[Dict] = None,
        preserve_layout: bool = True,
    ) -> Dict[str, Any]:
        """Extract text from screen."""
        if region:
            image = _capture_screen(region=region)
        elif self._last_capture:
            image = self._last_capture
        else:
            image = _capture_screen()
            self._last_capture = image
        
        ocr = self.manager.get_ocr()
        
        if hasattr(ocr, 'ocr'):
            result = ocr.ocr(image, detect_layout=preserve_layout)
            text = result.text if hasattr(result, 'text') else str(result)
        else:
            result = ocr.query(image, "Extract all text visible in this image.")
            text = result.answer or result.text
        
        return {
            "text": text,
            "preserve_layout": preserve_layout,
        }
    
    def find_text(
        self,
        text: str,
        exact_match: bool = False,
    ) -> Dict[str, Any]:
        """Find text on screen."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        match_type = "exact" if exact_match else "partial"
        prompt = f"Find the text '{text}' on this screen ({match_type} match). If found, describe its location and context."
        result = vlm.query(self._last_capture, prompt)
        
        text_result = result.answer or result.text
        found = "not found" not in text_result.lower() and "cannot find" not in text_result.lower()
        
        return {
            "found": found,
            "search_text": text,
            "result": text_result,
        }
    
    def extract_table(
        self,
        region: Optional[Dict] = None,
        format: str = "json",
    ) -> Dict[str, Any]:
        """Extract table data."""
        if region:
            image = _capture_screen(region=region)
        elif self._last_capture:
            image = self._last_capture
        else:
            image = _capture_screen()
        
        ocr = self.manager.get_ocr()
        
        if hasattr(ocr, 'table'):
            result = ocr.table(image)
            table_data = result.html if hasattr(result, 'html') else str(result)
        else:
            result = ocr.query(image, f"Extract the table data from this image and format it as {format}.")
            table_data = result.answer or result.text
        
        return {
            "table": table_data,
            "format": format,
        }
    
    def read_code(
        self,
        region: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Extract code from screen."""
        if region:
            image = _capture_screen(region=region)
        elif self._last_capture:
            image = self._last_capture
        else:
            image = _capture_screen()
        
        vlm = self.manager.get_vlm()
        result = vlm.query(
            image,
            "Extract any code visible in this image. Return the code exactly as shown, and identify the programming language."
        )
        
        return {
            "code": result.answer or result.text,
        }
    
    # ==========================================================================
    # OBJECT DETECTION
    # ==========================================================================
    
    def detect_objects(
        self,
        categories: Optional[List[str]] = None,
        min_confidence: float = 0.5,
    ) -> Dict[str, Any]:
        """Detect objects on screen."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        if categories:
            category_text = ", ".join(categories)
            prompt = f"Identify all instances of these objects on screen: {category_text}. List each with its approximate location."
        else:
            prompt = "Identify all distinct objects and UI elements visible on this screen. List each with its approximate position."
        
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "objects": result.answer or result.text,
            "categories": categories,
        }
    
    def count_objects(
        self,
        object_description: str,
    ) -> Dict[str, Any]:
        """Count objects on screen."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        result = vlm.query(
            self._last_capture,
            f"Count how many '{object_description}' are visible on this screen. Give the exact number."
        )
        
        text = result.answer or result.text
        
        # Try to extract number
        import re
        numbers = re.findall(r'\d+', text)
        count = int(numbers[0]) if numbers else None
        
        return {
            "object": object_description,
            "count": count,
            "description": text,
        }
    
    def locate_object(
        self,
        description: str,
    ) -> Dict[str, Any]:
        """Locate specific object."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        result = vlm.query(
            self._last_capture,
            f"Locate '{description}' on this screen. Describe its exact position as a percentage from top-left (e.g., 'at 30% from left, 50% from top')."
        )
        
        text = result.answer or result.text
        location = self._extract_location(text)
        
        return {
            "description": description,
            "found": location is not None or "not found" not in text.lower(),
            "location": location,
            "result": text,
        }
    
    def track_changes(
        self,
        previous_image_id: Optional[str] = None,
        sensitivity: str = "medium",
    ) -> Dict[str, Any]:
        """Detect changes from previous capture."""
        current = _capture_screen()
        
        if previous_image_id and previous_image_id in self._captures:
            previous = self._captures[previous_image_id]
        elif len(self._captures) > 0:
            previous = list(self._captures.values())[-1]
        else:
            return {"error": "No previous capture to compare"}
        
        # Simple difference detection
        current_arr = np.array(current)
        previous_arr = np.array(previous)
        
        if current_arr.shape == previous_arr.shape:
            diff = np.abs(current_arr.astype(float) - previous_arr.astype(float))
            change_pct = (diff > 30).mean() * 100  # Threshold
        else:
            change_pct = 100.0  # Resolution changed
        
        thresholds = {"low": 1.0, "medium": 5.0, "high": 10.0}
        threshold = thresholds.get(sensitivity, 5.0)
        changed = change_pct > threshold
        
        # Use VLM for detailed analysis if changed
        description = None
        if changed:
            vlm = self.manager.get_vlm()
            result = vlm.query(
                current,
                "Compare this screen to the previous state and describe what has changed."
            )
            description = result.answer or result.text
        
        self._last_capture = current
        
        return {
            "changed": changed,
            "change_percentage": round(change_pct, 2),
            "description": description,
            "sensitivity": sensitivity,
        }
    
    # ==========================================================================
    # VISUAL Q&A
    # ==========================================================================
    
    def ask_about_screen(
        self,
        question: str,
    ) -> Dict[str, Any]:
        """Answer question about screen."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        result = vlm.query(self._last_capture, question)
        
        return {
            "question": question,
            "answer": result.answer or result.text,
        }
    
    def verify_state(
        self,
        expected_state: str,
    ) -> Dict[str, Any]:
        """Verify screen state."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        result = vlm.query(
            self._last_capture,
            f"Verify: {expected_state}. Is this true based on what you see? Answer YES or NO, then explain."
        )
        
        text = result.answer or result.text
        verified = "yes" in text.lower().split()[0] if text else False
        
        return {
            "expected_state": expected_state,
            "verified": verified,
            "explanation": text,
        }
    
    def check_for_errors(
        self,
        include_warnings: bool = True,
    ) -> Dict[str, Any]:
        """Check for error messages."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        warning_text = " or warnings" if include_warnings else ""
        result = vlm.query(
            self._last_capture,
            f"Are there any error messages{warning_text} visible on this screen? If yes, list them. If no, say 'No errors found'."
        )
        
        text = result.answer or result.text
        has_errors = "no error" not in text.lower() or "errors found" in text.lower()
        
        return {
            "has_errors": has_errors,
            "details": text,
        }
    
    def compare_elements(
        self,
        element1: str,
        element2: str,
        comparison_type: str = "all",
    ) -> Dict[str, Any]:
        """Compare two elements."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        result = vlm.query(
            self._last_capture,
            f"Compare '{element1}' and '{element2}' on this screen. Describe their differences in terms of {comparison_type}."
        )
        
        return {
            "element1": element1,
            "element2": element2,
            "comparison": result.answer or result.text,
        }
    
    # ==========================================================================
    # ACTION PREDICTION
    # ==========================================================================
    
    def suggest_action(
        self,
        goal: str,
        previous_actions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Suggest next action for goal."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        history = ""
        if previous_actions:
            history = f"Previous actions taken: {', '.join(previous_actions)}. "
        
        prompt = f"{history}Goal: {goal}. Based on the current screen, what is the single best next action to take? Specify exactly what to click or type."
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "goal": goal,
            "suggested_action": result.answer or result.text,
        }
    
    def get_click_target(
        self,
        action_description: str,
    ) -> Dict[str, Any]:
        """Get click coordinates for action."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        result = vlm.query(
            self._last_capture,
            f"To '{action_description}', where exactly should I click? Give the position as percentage from top-left (e.g., 'x: 30%, y: 50%')."
        )
        
        text = result.answer or result.text
        location = self._extract_location(text)
        
        # Convert to pixels if we have location
        x, y = None, None
        if location:
            x = int((location[0] / 100) * self._last_capture.width)
            y = int((location[1] / 100) * self._last_capture.height)
        
        return {
            "action": action_description,
            "x": x,
            "y": y,
            "x_percent": location[0] if location else None,
            "y_percent": location[1] if location else None,
            "description": text,
        }
    
    def predict_typing_target(
        self,
        field_description: str,
    ) -> Dict[str, Any]:
        """Find where to type."""
        result = self.find_element(field_description, "text_field")
        return {
            "field": field_description,
            **result
        }
    
    def plan_navigation(
        self,
        destination: str,
        current_location: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Plan navigation steps."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        current = f" from '{current_location}'" if current_location else ""
        prompt = f"To navigate{current} to '{destination}', what are the step-by-step actions needed? List each click or action required."
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "destination": destination,
            "steps": result.answer or result.text,
        }
    
    # ==========================================================================
    # IMAGE ANALYSIS
    # ==========================================================================
    
    def analyze_image(
        self,
        image_path: str,
        analysis_type: str = "general",
    ) -> Dict[str, Any]:
        """Analyze an image file."""
        image = Image.open(image_path).convert("RGB")
        vlm = self.manager.get_vlm()
        
        prompts = {
            "general": "Describe this image in detail.",
            "objects": "List all objects visible in this image.",
            "text": "Extract all text visible in this image.",
            "colors": "Describe the main colors and color scheme of this image.",
            "all": "Provide a comprehensive analysis: describe the image, list objects, note colors, and extract any text.",
        }
        
        prompt = prompts.get(analysis_type, prompts["general"])
        result = vlm.query(image, prompt)
        
        return {
            "image_path": image_path,
            "analysis_type": analysis_type,
            "analysis": result.answer or result.text,
        }
    
    def compare_images(
        self,
        image1_path: str,
        image2_path: str,
    ) -> Dict[str, Any]:
        """Compare two images."""
        image1 = Image.open(image1_path).convert("RGB")
        image2 = Image.open(image2_path).convert("RGB")
        
        vlm = self.manager.get_vlm()
        
        # Analyze each image
        result1 = vlm.query(image1, "Describe this image briefly.")
        result2 = vlm.query(image2, "Describe this image briefly.")
        
        return {
            "image1": {"path": image1_path, "description": result1.answer or result1.text},
            "image2": {"path": image2_path, "description": result2.answer or result2.text},
        }
    
    def extract_from_image(
        self,
        image_path: str,
        extract_type: str,
    ) -> Dict[str, Any]:
        """Extract specific information from image."""
        image = Image.open(image_path).convert("RGB")
        vlm = self.manager.get_vlm()
        
        prompts = {
            "text": "Extract all text from this image.",
            "objects": "List all objects in this image.",
            "colors": "What are the main colors in this image?",
            "faces": "Describe any faces visible in this image.",
            "qr_code": "Is there a QR code in this image? If yes, describe it.",
            "barcode": "Is there a barcode in this image? If yes, describe it.",
        }
        
        prompt = prompts.get(extract_type, f"Extract {extract_type} from this image.")
        result = vlm.query(image, prompt)
        
        return {
            "extract_type": extract_type,
            "extracted": result.answer or result.text,
        }
    
    # ==========================================================================
    # DOCUMENT ANALYSIS
    # ==========================================================================
    
    def analyze_document(
        self,
        analysis_type: str = "summary",
    ) -> Dict[str, Any]:
        """Analyze document on screen."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        prompts = {
            "summary": "Summarize the main content of this document.",
            "structure": "Describe the structure of this document (sections, headings, etc.).",
            "key_points": "List the key points from this document.",
            "full_text": "Extract all text from this document.",
        }
        
        prompt = prompts.get(analysis_type, prompts["summary"])
        result = vlm.query(self._last_capture, prompt)
        
        return {
            "analysis_type": analysis_type,
            "analysis": result.answer or result.text,
        }
    
    def read_form(
        self,
        include_empty_fields: bool = True,
    ) -> Dict[str, Any]:
        """Read form on screen."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        empty_text = " including empty fields" if include_empty_fields else ""
        result = vlm.query(
            self._last_capture,
            f"Read all form fields{empty_text} visible on this screen. List each field with its label and value."
        )
        
        return {
            "form_data": result.answer or result.text,
        }
    
    def extract_chart_data(
        self,
        chart_type: str = "auto",
    ) -> Dict[str, Any]:
        """Extract chart data."""
        if self._last_capture is None:
            self.capture_screen()
        
        vlm = self.manager.get_vlm()
        
        chart_hint = "" if chart_type == "auto" else f" ({chart_type} chart)"
        result = vlm.query(
            self._last_capture,
            f"Extract the data from the chart{chart_hint} visible on this screen. List the values and labels."
        )
        
        return {
            "chart_type": chart_type,
            "data": result.answer or result.text,
        }
    
    # ==========================================================================
    # UTILITY
    # ==========================================================================
    
    def highlight_element(
        self,
        element_description: str,
        color: str = "red",
    ) -> Dict[str, Any]:
        """Highlight element (virtual)."""
        result = self.find_element(element_description)
        return {
            "highlighted": element_description,
            "color": color,
            "location": result.get("location"),
        }
    
    def wait_for_element(
        self,
        element_description: str,
        timeout_seconds: int = 10,
    ) -> Dict[str, Any]:
        """Wait for element to appear."""
        start = time.time()
        
        while time.time() - start < timeout_seconds:
            self.capture_screen()
            result = self.find_element(element_description)
            
            if result.get("found"):
                return {
                    "found": True,
                    "element": element_description,
                    "waited_seconds": time.time() - start,
                    **result,
                }
            
            time.sleep(0.5)
        
        return {
            "found": False,
            "element": element_description,
            "timeout": True,
        }
    
    def wait_for_change(
        self,
        region: Optional[Dict] = None,
        timeout_seconds: int = 10,
    ) -> Dict[str, Any]:
        """Wait for screen to change."""
        initial = _capture_screen(region=region)
        start = time.time()
        
        while time.time() - start < timeout_seconds:
            time.sleep(0.5)
            current = _capture_screen(region=region)
            
            # Compare
            initial_arr = np.array(initial)
            current_arr = np.array(current)
            
            if initial_arr.shape == current_arr.shape:
                diff = np.abs(initial_arr.astype(float) - current_arr.astype(float))
                if (diff > 30).mean() > 0.01:  # 1% change threshold
                    self._last_capture = current
                    return {
                        "changed": True,
                        "waited_seconds": time.time() - start,
                    }
        
        return {
            "changed": False,
            "timeout": True,
        }
    
    # ==========================================================================
    # HELPERS
    # ==========================================================================
    
    def _extract_location(self, text: str) -> Optional[Tuple[float, float]]:
        """Extract percentage coordinates from text."""
        import re
        
        # Look for patterns like "30%, 50%" or "x: 30%, y: 50%"
        patterns = [
            r'(\d+(?:\.\d+)?)\s*%.*?(\d+(?:\.\d+)?)\s*%',
            r'x[:\s]*(\d+(?:\.\d+)?)\s*%.*?y[:\s]*(\d+(?:\.\d+)?)\s*%',
            r'(\d+(?:\.\d+)?)\s*%\s*from\s*left.*?(\d+(?:\.\d+)?)\s*%\s*from\s*top',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return (float(match.group(1)), float(match.group(2)))
        
        return None
