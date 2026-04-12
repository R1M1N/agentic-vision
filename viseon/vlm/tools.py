"""
Vision Tools - High-Level API for Vision Tasks

Provides simple, tool-like functions for common vision tasks.
Automatically manages model loading and output formatting.

These tools are designed to be used in agentic workflows
similar to vision-agent's tool interface.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from .base import VLMOutput, BoundingBox, Point, OCRResult
from .loader import VLMLoader, get_models_for_task

logger = logging.getLogger(__name__)

# Global loader instance for tool functions
_loader: Optional[VLMLoader] = None


def get_loader(max_vram_gb: float = 12.0) -> VLMLoader:
    """Get or create global loader instance"""
    global _loader
    if _loader is None:
        _loader = VLMLoader(max_vram_gb=max_vram_gb)
    return _loader


def set_loader(loader: VLMLoader) -> None:
    """Set custom loader instance"""
    global _loader
    _loader = loader


# =============================================================================
# DETECTION TOOLS
# =============================================================================

def detect_objects(
    image: Union[Image.Image, np.ndarray, str],
    prompt: str = "",
    model: str = "florence2",
    threshold: float = 0.3,
) -> List[Dict[str, Any]]:
    """
    Detect objects in an image.
    
    Args:
        image: Input image (PIL, numpy, or path)
        prompt: Optional object classes to detect (e.g., "person, car")
                If empty, detects all objects
        model: Model to use ('florence2', 'moondream3')
        threshold: Confidence threshold
        
    Returns:
        List of detections, each with:
        {'label': str, 'box': [x1, y1, x2, y2], 'confidence': float}
        
    Example:
        >>> detections = detect_objects(image, "person, dog")
        >>> for det in detections:
        ...     print(f"{det['label']}: {det['confidence']:.2f}")
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    result = vlm.detect(image, prompt, threshold=threshold)
    
    # Convert to simple dict format
    detections = []
    for box in result.boxes:
        detections.append({
            "label": box.label,
            "box": [box.x_min, box.y_min, box.x_max, box.y_max],
            "confidence": box.confidence,
        })
    
    return detections


def ground_objects(
    image: Union[Image.Image, np.ndarray, str],
    phrase: str,
    model: str = "florence2",
) -> List[Dict[str, Any]]:
    """
    Find objects in image matching a phrase.
    
    Args:
        image: Input image
        phrase: Natural language description (e.g., "the red car on the left")
        model: Model to use
        
    Returns:
        List of grounded boxes
        
    Example:
        >>> boxes = ground_objects(image, "the person wearing blue")
        >>> print(boxes[0]['box'])
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    if hasattr(vlm, 'ground'):
        result = vlm.ground(image, phrase)
    else:
        result = vlm.detect(image, phrase)
    
    detections = []
    for box in result.boxes:
        detections.append({
            "label": phrase,
            "box": [box.x_min, box.y_min, box.x_max, box.y_max],
            "confidence": box.confidence,
        })
    
    return detections


def point_to_object(
    image: Union[Image.Image, np.ndarray, str],
    target: str,
    model: str = "moondream3",
) -> List[Dict[str, float]]:
    """
    Locate specific object in image, returning center point(s).
    
    Args:
        image: Input image
        target: Object to find (e.g., "the submit button")
        model: Model to use
        
    Returns:
        List of points: [{'x': float, 'y': float}, ...]
        Coordinates are normalized [0, 1]
        
    Example:
        >>> points = point_to_object(screenshot, "login button")
        >>> click_at(points[0]['x'], points[0]['y'])
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    result = vlm.point(image, target)
    
    return [{"x": p.x, "y": p.y} for p in result.points]


# =============================================================================
# CAPTIONING TOOLS
# =============================================================================

def caption_image(
    image: Union[Image.Image, np.ndarray, str],
    length: str = "normal",
    model: str = "moondream3",
) -> str:
    """
    Generate caption for an image.
    
    Args:
        image: Input image
        length: 'short', 'normal', or 'long'/'detailed'
        model: Model to use
        
    Returns:
        Caption string
        
    Example:
        >>> caption = caption_image(photo, length="detailed")
        >>> print(caption)
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    result = vlm.caption(image, length=length)
    return result.caption or result.text


def describe_region(
    image: Union[Image.Image, np.ndarray, str],
    bbox: Optional[Tuple[float, float, float, float]] = None,
    model: str = "florence2",
) -> str:
    """
    Describe a specific region or all regions in image.
    
    Args:
        image: Input image
        bbox: Optional region as (x1, y1, x2, y2) normalized coords
        model: Model to use
        
    Returns:
        Region description(s)
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    if hasattr(vlm, 'describe_region'):
        result = vlm.describe_region(image, bbox)
        return result.text
    else:
        result = vlm.caption(image, length="long")
        return result.caption or result.text


# =============================================================================
# VQA TOOLS  
# =============================================================================

def ask_about_image(
    image: Union[Image.Image, np.ndarray, str],
    question: str,
    model: str = "moondream3",
) -> str:
    """
    Ask a question about an image.
    
    Args:
        image: Input image
        question: Question to answer
        model: Model to use ('moondream3', 'qwen_vl')
        
    Returns:
        Answer string
        
    Example:
        >>> answer = ask_about_image(photo, "How many people are there?")
        >>> print(answer)  # "There are 5 people in the image"
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    result = vlm.query(image, question)
    return result.answer or result.text


def reason_about_image(
    image: Union[Image.Image, np.ndarray, str],
    question: str,
    model: str = "qwen3_vl_thinking",
) -> Dict[str, str]:
    """
    Answer question with chain-of-thought reasoning.
    
    Args:
        image: Input image
        question: Question requiring reasoning
        model: Model to use (should support reasoning)
        
    Returns:
        Dict with 'reasoning' and 'answer' keys
        
    Example:
        >>> result = reason_about_image(chart, "What trend does this show?")
        >>> print(result['reasoning'])  # Step-by-step analysis
        >>> print(result['answer'])     # Final conclusion
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    result = vlm.query(image, question, reasoning=True)
    
    return {
        "reasoning": result.reasoning,
        "answer": result.answer or result.text,
    }


# =============================================================================
# OCR TOOLS
# =============================================================================

def extract_text(
    image: Union[Image.Image, np.ndarray, str],
    preserve_layout: bool = True,
    model: str = "hunyuan_ocr",
) -> str:
    """
    Extract all text from an image.
    
    Args:
        image: Input image
        preserve_layout: Keep document structure
        model: Model to use ('hunyuan_ocr', 'dots_ocr', 'qwen_vl')
        
    Returns:
        Extracted text
        
    Example:
        >>> text = extract_text(document_image)
        >>> print(text)
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    result = vlm.ocr(image, detect_layout=preserve_layout)
    return result.text


def extract_tables(
    image: Union[Image.Image, np.ndarray, str],
    model: str = "hunyuan_ocr",
) -> List[str]:
    """
    Extract tables from document image as HTML.
    
    Args:
        image: Document image
        model: Model to use
        
    Returns:
        List of HTML table strings
        
    Example:
        >>> tables = extract_tables(spreadsheet_image)
        >>> for table_html in tables:
        ...     print(table_html)
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    if hasattr(vlm, 'extract_table'):
        result = vlm.extract_table(image)
    else:
        result = vlm.ocr(image)
    
    return [t.html for t in result.tables]


def extract_formulas(
    image: Union[Image.Image, np.ndarray, str],
    model: str = "hunyuan_ocr",
) -> List[str]:
    """
    Extract mathematical formulas as LaTeX.
    
    Args:
        image: Image containing formulas
        model: Model to use
        
    Returns:
        List of LaTeX formula strings
        
    Example:
        >>> formulas = extract_formulas(equation_image)
        >>> print(formulas[0])  # "\\frac{a}{b} + c^2"
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    if hasattr(vlm, 'extract_formula'):
        result = vlm.extract_formula(image)
    else:
        result = vlm.ocr(image)
    
    return [f.latex for f in result.formulas]


# =============================================================================
# AGENT TOOLS
# =============================================================================

def predict_action(
    screenshot: Union[Image.Image, np.ndarray, str],
    instruction: str,
    history: Optional[List[Dict]] = None,
    model: str = "fara",
) -> Dict[str, Any]:
    """
    Predict next action for GUI automation.
    
    Args:
        screenshot: Current screen state
        instruction: Task to accomplish
        history: Previous actions taken
        model: Model to use ('fara', 'ui_tars')
        
    Returns:
        Action dict with:
        {'action': str, 'x': float, 'y': float, 'text': str (optional)}
        
    Example:
        >>> action = predict_action(screen, "Click search button")
        >>> print(action)  # {'action': 'click', 'x': 0.8, 'y': 0.1}
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    result = vlm.act(screenshot, instruction, history=history)
    return result.action or {"action": "none"}


def find_ui_element(
    screenshot: Union[Image.Image, np.ndarray, str],
    element: str,
    model: str = "fara",
) -> List[Dict[str, float]]:
    """
    Find UI element in screenshot.
    
    Args:
        screenshot: Screen image
        element: Element description (e.g., "submit button")
        model: Model to use
        
    Returns:
        List of bounding boxes for matching elements
        
    Example:
        >>> buttons = find_ui_element(screen, "login button")
        >>> print(buttons[0])  # {'x1': 0.7, 'y1': 0.9, 'x2': 0.9, 'y2': 0.95}
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    if hasattr(vlm, 'ground'):
        result = vlm.ground(screenshot, element)
    else:
        result = vlm.detect(screenshot, element)
    
    return [
        {"x1": b.x_min, "y1": b.y_min, "x2": b.x_max, "y2": b.y_max}
        for b in result.boxes
    ]


def understand_screen(
    screenshot: Union[Image.Image, np.ndarray, str],
    model: str = "fara",
) -> str:
    """
    Describe UI elements visible on screen.
    
    Args:
        screenshot: Screen image
        model: Model to use
        
    Returns:
        Description of screen content
    """
    loader = get_loader()
    vlm = loader.load(model)
    
    if hasattr(vlm, 'understand'):
        result = vlm.understand(screenshot)
        return result.text
    else:
        result = vlm.caption(screenshot, length="long")
        return result.caption or result.text


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_available_tools() -> Dict[str, str]:
    """Get list of available tool functions with descriptions"""
    tools = {
        # Detection
        "detect_objects": "Detect objects in image using text prompt",
        "ground_objects": "Find objects matching natural language description",
        "point_to_object": "Get center point of object in image",
        # Caption
        "caption_image": "Generate image description",
        "describe_region": "Describe specific region in image",
        # VQA
        "ask_about_image": "Answer question about image",
        "reason_about_image": "Answer with chain-of-thought reasoning",
        # OCR
        "extract_text": "Extract text from document/image",
        "extract_tables": "Extract tables as HTML",
        "extract_formulas": "Extract math formulas as LaTeX",
        # Agent
        "predict_action": "Predict GUI action from screenshot",
        "find_ui_element": "Find UI element location",
        "understand_screen": "Describe screen content",
    }
    return tools


def list_loaded_models() -> List[str]:
    """List currently loaded models"""
    return get_loader().get_loaded_models()


def unload_all_models() -> None:
    """Unload all models to free VRAM"""
    get_loader().unload_all()
