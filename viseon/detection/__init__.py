"""
Grounding DINO Integration

Zero-shot object detection with text prompts.
Find ANY element on screen without training.
"""

import gc
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class GroundedBox:
    """A detected bounding box with grounding information"""
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    label: str
    confidence: float
    phrase: str  # Original phrase that matched
    
    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x_min + self.x_max) // 2, (self.y_min + self.y_max) // 2)
    
    @property
    def width(self) -> int:
        return self.x_max - self.x_min
    
    @property
    def height(self) -> int:
        return self.y_max - self.y_min
    
    @property
    def area(self) -> int:
        return self.width * self.height
    
    def to_dict(self) -> Dict:
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
            "center": self.center,
            "label": self.label,
            "confidence": self.confidence,
            "phrase": self.phrase,
        }


class GroundingDINO:
    """
    Zero-shot object detection with text prompts using Grounding DINO.
    
    Detects objects on screen based on natural language descriptions.
    
    Example:
        gdino = GroundingDINO()
        
        # Detect by text
        boxes = gdino.detect(image, "button. icon. text field")
        for box in boxes:
            print(f"{box.label}: {box.center}")
        
        # Ground a specific phrase
        box = gdino.ground(image, "the submit button")
    """
    
    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: str = "auto",
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ):
        self.model_id = model_id
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        
        self._model = None
        self._processor = None
        self._loaded = False
    
    def load(self):
        """Load the model"""
        if self._loaded:
            return
        
        try:
            import torch
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        except ImportError:
            raise ImportError(
                "Grounding DINO requires: pip install transformers torch"
            )
        
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Loading Grounding DINO: {self.model_id}")
        
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        
        self._loaded = True
        logger.info("Grounding DINO loaded")
    
    def unload(self):
        """Unload model to free memory"""
        if self._model:
            del self._model
            self._model = None
        if self._processor:
            del self._processor
            self._processor = None
        self._loaded = False
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass
    
    def detect(
        self,
        image: Union[Image.Image, str, np.ndarray],
        text_prompt: str,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
    ) -> List[GroundedBox]:
        """
        Detect objects matching text prompt.
        
        Args:
            image: Input image
            text_prompt: Objects to detect, separated by periods (e.g., "button. icon. link")
            box_threshold: Confidence threshold for boxes
            text_threshold: Confidence threshold for text matching
            
        Returns:
            List of detected boxes
        """
        self.load()
        
        import torch
        
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Process
        inputs = self._processor(
            images=image,
            text=text_prompt,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self._model(**inputs)
        
        # Post-process
        box_thresh = box_threshold or self.box_threshold
        text_thresh = text_threshold or self.text_threshold
        
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_thresh,
            text_threshold=text_thresh,
            target_sizes=[(image.height, image.width)],
        )[0]
        
        # Convert to GroundedBox
        boxes = []
        for box, score, label in zip(
            results["boxes"],
            results["scores"],
            results["labels"],
        ):
            x_min, y_min, x_max, y_max = box.tolist()
            boxes.append(GroundedBox(
                x_min=int(x_min),
                y_min=int(y_min),
                x_max=int(x_max),
                y_max=int(y_max),
                label=label,
                confidence=float(score),
                phrase=text_prompt,
            ))
        
        # Sort by confidence
        boxes.sort(key=lambda b: b.confidence, reverse=True)
        
        return boxes
    
    def ground(
        self,
        image: Union[Image.Image, str, np.ndarray],
        phrase: str,
    ) -> Optional[GroundedBox]:
        """
        Ground a single phrase to a specific location.
        
        Returns the best matching box for the phrase.
        """
        boxes = self.detect(image, phrase)
        return boxes[0] if boxes else None
    
    def detect_multiple(
        self,
        image: Union[Image.Image, str, np.ndarray],
        prompts: List[str],
    ) -> Dict[str, List[GroundedBox]]:
        """
        Detect multiple different object types.
        
        Args:
            image: Input image
            prompts: List of object descriptions
            
        Returns:
            Dict mapping prompt to detected boxes
        """
        results = {}
        for prompt in prompts:
            boxes = self.detect(image, prompt)
            results[prompt] = boxes
        return results


# =============================================================================
# GROUNDING TOOLS
# =============================================================================

GROUNDING_TOOLS = [
    {
        "name": "detect_anything",
        "description": "Detect any objects on screen by text description. Use periods to separate multiple types (e.g., 'button. icon. text field').",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Objects to detect (e.g., 'button. close icon. input field')"
                },
                "min_confidence": {
                    "type": "number",
                    "description": "Minimum confidence (0-1)",
                    "default": 0.25
                }
            },
            "required": ["prompt"]
        }
    },
    {
        "name": "ground_element",
        "description": "Find the exact location of a specific element described in natural language.",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Element to locate (e.g., 'the submit button', 'search icon')"
                }
            },
            "required": ["description"]
        }
    },
    {
        "name": "find_all_matching",
        "description": "Find all instances of elements matching a description.",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "What to find"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results",
                    "default": 10
                }
            },
            "required": ["description"]
        }
    },
]


def get_grounding_tool_definitions() -> List[Dict]:
    """Get grounding tool definitions"""
    return GROUNDING_TOOLS


# Global instance
_gdino: Optional[GroundingDINO] = None


def get_grounding_dino() -> GroundingDINO:
    """Get or create global Grounding DINO instance"""
    global _gdino
    if _gdino is None:
        _gdino = GroundingDINO()
    return _gdino


def detect(
    image: Union[Image.Image, str],
    prompt: str,
) -> List[GroundedBox]:
    """Quick detection"""
    return get_grounding_dino().detect(image, prompt)


def ground(
    image: Union[Image.Image, str],
    phrase: str,
) -> Optional[GroundedBox]:
    """Quick grounding"""
    return get_grounding_dino().ground(image, phrase)
