"""
Vision Tools for Desktop AI Agent

Comprehensive toolkit for LLM tool-calling with vision capabilities.
Designed to be the "eyes" of a Desktop AI Agent powered by a thinking model.

Features:
- Tool definitions compatible with OpenAI/Anthropic function calling
- Screen capture and analysis
- GUI element detection and interaction
- OCR for text extraction
- Object detection and tracking
- Visual reasoning and Q&A
- Action prediction for automation

Memory-optimized to run alongside:
- Qwen3-4B-Thinking (4-bit)
- Whisper (speech recognition)
- Kokoro (TTS)
"""

import base64
import gc
import io
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


# =============================================================================
# TOOL DEFINITIONS (for LLM function calling)
# =============================================================================

VISION_TOOLS = [
    # ==========================================================================
    # SCREEN & CAPTURE TOOLS
    # ==========================================================================
    {
        "name": "capture_screen",
        "description": "Capture the current screen or a specific monitor. Returns the screenshot as an image.",
        "parameters": {
            "type": "object",
            "properties": {
                "monitor": {
                    "type": "integer",
                    "description": "Monitor index (0 for primary, -1 for all). Default: 0",
                    "default": 0
                },
                "region": {
                    "type": "object",
                    "description": "Optional region to capture: {x, y, width, height}",
                    "properties": {
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "width": {"type": "integer"},
                        "height": {"type": "integer"}
                    }
                }
            },
            "required": []
        }
    },
    {
        "name": "capture_window",
        "description": "Capture a specific window by title or the active/focused window.",
        "parameters": {
            "type": "object",
            "properties": {
                "window_title": {
                    "type": "string",
                    "description": "Window title (partial match). If empty, captures active window."
                },
                "include_frame": {
                    "type": "boolean",
                    "description": "Include window decorations/frame. Default: True",
                    "default": True
                }
            },
            "required": []
        }
    },
    
    # ==========================================================================
    # SCREEN ANALYSIS TOOLS
    # ==========================================================================
    {
        "name": "describe_screen",
        "description": "Get a detailed natural language description of what's currently on screen. Useful for understanding the current state of the desktop.",
        "parameters": {
            "type": "object",
            "properties": {
                "detail_level": {
                    "type": "string",
                    "enum": ["brief", "normal", "detailed"],
                    "description": "Level of detail in the description. Default: normal",
                    "default": "normal"
                },
                "focus_area": {
                    "type": "string",
                    "description": "Optional area to focus on: 'center', 'top', 'bottom', 'left', 'right'"
                }
            },
            "required": []
        }
    },
    {
        "name": "identify_application",
        "description": "Identify what application or website is currently in focus and describe its state.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "analyze_layout",
        "description": "Analyze the visual layout and structure of the screen. Returns information about regions, panels, and content organization.",
        "parameters": {
            "type": "object",
            "properties": {
                "include_coordinates": {
                    "type": "boolean",
                    "description": "Include pixel coordinates for each region",
                    "default": True
                }
            },
            "required": []
        }
    },
    
    # ==========================================================================
    # GUI ELEMENT DETECTION TOOLS  
    # ==========================================================================
    {
        "name": "find_element",
        "description": "Find a specific UI element on screen by description. Returns the element's location and bounding box.",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Natural language description of the element to find (e.g., 'the search button', 'close icon', 'submit button')"
                },
                "element_type": {
                    "type": "string",
                    "enum": ["button", "text_field", "icon", "link", "checkbox", "dropdown", "slider", "any"],
                    "description": "Type of element to look for. Default: any",
                    "default": "any"
                }
            },
            "required": ["description"]
        }
    },
    {
        "name": "find_all_elements",
        "description": "Find all UI elements of a specific type on screen. Returns a list of elements with their locations.",
        "parameters": {
            "type": "object",
            "properties": {
                "element_type": {
                    "type": "string",
                    "enum": ["button", "text_field", "icon", "link", "checkbox", "dropdown", "image", "all"],
                    "description": "Type of elements to find"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of elements to return. Default: 20",
                    "default": 20
                }
            },
            "required": ["element_type"]
        }
    },
    {
        "name": "get_element_at",
        "description": "Get information about the UI element at specific screen coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "X coordinate"},
                "y": {"type": "integer", "description": "Y coordinate"}
            },
            "required": ["x", "y"]
        }
    },
    {
        "name": "find_clickable",
        "description": "Find all clickable elements (buttons, links, icons) on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "include_icons": {
                    "type": "boolean",
                    "description": "Include icon buttons",
                    "default": True
                }
            },
            "required": []
        }
    },
    {
        "name": "find_text_fields",
        "description": "Find all text input fields on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "include_search_bars": {
                    "type": "boolean",
                    "description": "Include search bars",
                    "default": True
                }
            },
            "required": []
        }
    },
    
    # ==========================================================================
    # OCR & TEXT TOOLS
    # ==========================================================================
    {
        "name": "read_text",
        "description": "Extract all visible text from the screen or a specific region using OCR.",
        "parameters": {
            "type": "object",
            "properties": {
                "region": {
                    "type": "object",
                    "description": "Optional region: {x, y, width, height}",
                    "properties": {
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "width": {"type": "integer"},
                        "height": {"type": "integer"}
                    }
                },
                "preserve_layout": {
                    "type": "boolean",
                    "description": "Preserve spatial layout of text",
                    "default": True
                }
            },
            "required": []
        }
    },
    {
        "name": "find_text",
        "description": "Find specific text on screen and return its location.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to search for (case-insensitive partial match)"
                },
                "exact_match": {
                    "type": "boolean",
                    "description": "Require exact match",
                    "default": False
                }
            },
            "required": ["text"]
        }
    },
    {
        "name": "read_selected_text",
        "description": "Read text from the currently selected/highlighted area on screen.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "extract_table",
        "description": "Extract tabular data from screen and return as structured data.",
        "parameters": {
            "type": "object",
            "properties": {
                "region": {
                    "type": "object",
                    "description": "Region containing the table"
                },
                "format": {
                    "type": "string",
                    "enum": ["json", "csv", "markdown"],
                    "description": "Output format. Default: json",
                    "default": "json"
                }
            },
            "required": []
        }
    },
    {
        "name": "read_code",
        "description": "Extract and format code from the screen, with language detection.",
        "parameters": {
            "type": "object",
            "properties": {
                "region": {
                    "type": "object",
                    "description": "Region containing code"
                }
            },
            "required": []
        }
    },
    
    # ==========================================================================
    # OBJECT DETECTION TOOLS
    # ==========================================================================
    {
        "name": "detect_objects",
        "description": "Detect and identify objects/items visible on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "categories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific categories to detect (e.g., ['person', 'car']). Empty for all."
                },
                "min_confidence": {
                    "type": "number",
                    "description": "Minimum confidence threshold (0-1). Default: 0.5",
                    "default": 0.5
                }
            },
            "required": []
        }
    },
    {
        "name": "count_objects",
        "description": "Count the number of specific objects on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "object_description": {
                    "type": "string",
                    "description": "What to count (e.g., 'people', 'windows', 'icons')"
                }
            },
            "required": ["object_description"]
        }
    },
    {
        "name": "locate_object",
        "description": "Find the precise location of a specific object described in natural language.",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Description of the object to locate"
                }
            },
            "required": ["description"]
        }
    },
    {
        "name": "track_changes",
        "description": "Compare current screen with a previous capture to detect changes.",
        "parameters": {
            "type": "object",
            "properties": {
                "previous_image_id": {
                    "type": "string",
                    "description": "ID of the previous capture to compare with"
                },
                "sensitivity": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "Change detection sensitivity. Default: medium",
                    "default": "medium"
                }
            },
            "required": []
        }
    },
    
    # ==========================================================================
    # VISUAL Q&A TOOLS
    # ==========================================================================
    {
        "name": "ask_about_screen",
        "description": "Ask any question about what's visible on the screen. The primary tool for visual understanding.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Question about the screen content"
                }
            },
            "required": ["question"]
        }
    },
    {
        "name": "compare_elements",
        "description": "Compare two UI elements or regions on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "element1": {
                    "type": "string",
                    "description": "Description of first element"
                },
                "element2": {
                    "type": "string",
                    "description": "Description of second element"
                },
                "comparison_type": {
                    "type": "string",
                    "enum": ["visual", "text", "position", "all"],
                    "default": "all"
                }
            },
            "required": ["element1", "element2"]
        }
    },
    {
        "name": "verify_state",
        "description": "Verify if the screen is in an expected state. Useful for checking if an action succeeded.",
        "parameters": {
            "type": "object",
            "properties": {
                "expected_state": {
                    "type": "string",
                    "description": "Description of the expected state (e.g., 'the file is saved', 'the dialog is closed')"
                }
            },
            "required": ["expected_state"]
        }
    },
    {
        "name": "check_for_errors",
        "description": "Check if there are any error messages, warnings, or alerts visible on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "include_warnings": {
                    "type": "boolean",
                    "description": "Include warning messages",
                    "default": True
                }
            },
            "required": []
        }
    },
    
    # ==========================================================================
    # ACTION PREDICTION TOOLS
    # ==========================================================================
    {
        "name": "suggest_action",
        "description": "Given a goal, suggest the next action to take based on the current screen state.",
        "parameters": {
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "What you're trying to accomplish"
                },
                "previous_actions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of previous actions taken"
                }
            },
            "required": ["goal"]
        }
    },
    {
        "name": "get_click_target",
        "description": "Get the exact coordinates to click for a specific action.",
        "parameters": {
            "type": "object",
            "properties": {
                "action_description": {
                    "type": "string",
                    "description": "What you want to click (e.g., 'the submit button', 'the X to close')"
                }
            },
            "required": ["action_description"]
        }
    },
    {
        "name": "predict_typing_target",
        "description": "Find where to type for a specific input field.",
        "parameters": {
            "type": "object",
            "properties": {
                "field_description": {
                    "type": "string",
                    "description": "Description of the input field (e.g., 'username field', 'search box')"
                }
            },
            "required": ["field_description"]
        }
    },
    {
        "name": "plan_navigation",
        "description": "Plan a sequence of actions to navigate to a specific destination.",
        "parameters": {
            "type": "object",
            "properties": {
                "destination": {
                    "type": "string",
                    "description": "Where you want to navigate to"
                },
                "current_location": {
                    "type": "string",
                    "description": "Description of current location (optional)"
                }
            },
            "required": ["destination"]
        }
    },
    
    # ==========================================================================
    # IMAGE ANALYSIS TOOLS (for files/photos)
    # ==========================================================================
    {
        "name": "analyze_image",
        "description": "Analyze an image file (not screen). Describe its contents in detail.",
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {
                    "type": "string",
                    "description": "Path to the image file"
                },
                "analysis_type": {
                    "type": "string",
                    "enum": ["general", "objects", "text", "faces", "colors", "all"],
                    "default": "general"
                }
            },
            "required": ["image_path"]
        }
    },
    {
        "name": "compare_images",
        "description": "Compare two images and describe the differences.",
        "parameters": {
            "type": "object",
            "properties": {
                "image1_path": {"type": "string"},
                "image2_path": {"type": "string"}
            },
            "required": ["image1_path", "image2_path"]
        }
    },
    {
        "name": "extract_from_image",
        "description": "Extract specific information from an image (text, objects, colors, etc.).",
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "extract_type": {
                    "type": "string",
                    "enum": ["text", "objects", "faces", "colors", "qr_code", "barcode"],
                    "description": "What to extract"
                }
            },
            "required": ["image_path", "extract_type"]
        }
    },
    
    # ==========================================================================
    # DOCUMENT ANALYSIS TOOLS
    # ==========================================================================
    {
        "name": "analyze_document",
        "description": "Analyze a document visible on screen (PDF, Word, etc.)",
        "parameters": {
            "type": "object",
            "properties": {
                "analysis_type": {
                    "type": "string",
                    "enum": ["summary", "structure", "key_points", "full_text"],
                    "default": "summary"
                }
            },
            "required": []
        }
    },
    {
        "name": "read_form",
        "description": "Read and extract data from a form visible on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "include_empty_fields": {
                    "type": "boolean",
                    "default": True
                }
            },
            "required": []
        }
    },
    {
        "name": "extract_chart_data",
        "description": "Extract data from a chart or graph visible on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "pie", "scatter", "auto"],
                    "default": "auto"
                }
            },
            "required": []
        }
    },
    
    # ==========================================================================
    # UTILITY TOOLS
    # ==========================================================================
    {
        "name": "get_screen_info",
        "description": "Get information about the screen setup (resolution, monitors, etc.)",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "save_screenshot",
        "description": "Save the current screen as an image file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to save the screenshot"
                },
                "format": {
                    "type": "string",
                    "enum": ["png", "jpg", "webp"],
                    "default": "png"
                }
            },
            "required": ["path"]
        }
    },
    {
        "name": "highlight_element",
        "description": "Visually highlight an element on screen (for debugging/visualization).",
        "parameters": {
            "type": "object",
            "properties": {
                "element_description": {
                    "type": "string",
                    "description": "Element to highlight"
                },
                "color": {
                    "type": "string",
                    "default": "red"
                }
            },
            "required": ["element_description"]
        }
    },
    {
        "name": "wait_for_element",
        "description": "Wait for a specific element to appear on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "element_description": {
                    "type": "string",
                    "description": "Element to wait for"
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Maximum time to wait",
                    "default": 10
                }
            },
            "required": ["element_description"]
        }
    },
    {
        "name": "wait_for_change",
        "description": "Wait for the screen to change from its current state.",
        "parameters": {
            "type": "object",
            "properties": {
                "region": {
                    "type": "object",
                    "description": "Optional region to monitor"
                },
                "timeout_seconds": {
                    "type": "integer",
                    "default": 10
                }
            },
            "required": []
        }
    },
]


def get_tool_definitions() -> List[Dict]:
    """Get all vision tool definitions for LLM function calling."""
    return VISION_TOOLS


def get_tool_names() -> List[str]:
    """Get list of all tool names."""
    return [t["name"] for t in VISION_TOOLS]


def get_tool_by_name(name: str) -> Optional[Dict]:
    """Get a specific tool definition by name."""
    for tool in VISION_TOOLS:
        if tool["name"] == name:
            return tool
    return None


def format_for_openai() -> List[Dict]:
    """Format tools for OpenAI function calling."""
    return [
        {
            "type": "function",
            "function": tool
        }
        for tool in VISION_TOOLS
    ]


def format_for_anthropic() -> List[Dict]:
    """Format tools for Anthropic tool use."""
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["parameters"]
        }
        for tool in VISION_TOOLS
    ]


# =============================================================================
# TOOL CATEGORIES (for organization)
# =============================================================================

TOOL_CATEGORIES = {
    "screen_capture": [
        "capture_screen",
        "capture_window",
        "save_screenshot",
    ],
    "screen_analysis": [
        "describe_screen",
        "identify_application",
        "analyze_layout",
    ],
    "gui_elements": [
        "find_element",
        "find_all_elements",
        "get_element_at",
        "find_clickable",
        "find_text_fields",
    ],
    "ocr_text": [
        "read_text",
        "find_text",
        "read_selected_text",
        "extract_table",
        "read_code",
    ],
    "object_detection": [
        "detect_objects",
        "count_objects",
        "locate_object",
        "track_changes",
    ],
    "visual_qa": [
        "ask_about_screen",
        "compare_elements",
        "verify_state",
        "check_for_errors",
    ],
    "action_prediction": [
        "suggest_action",
        "get_click_target",
        "predict_typing_target",
        "plan_navigation",
    ],
    "image_analysis": [
        "analyze_image",
        "compare_images",
        "extract_from_image",
    ],
    "document_analysis": [
        "analyze_document",
        "read_form",
        "extract_chart_data",
    ],
    "utility": [
        "get_screen_info",
        "highlight_element",
        "wait_for_element",
        "wait_for_change",
    ],
}


def get_tools_by_category(category: str) -> List[str]:
    """Get tool names in a category."""
    return TOOL_CATEGORIES.get(category, [])


def get_all_categories() -> List[str]:
    """Get all tool categories."""
    return list(TOOL_CATEGORIES.keys())
