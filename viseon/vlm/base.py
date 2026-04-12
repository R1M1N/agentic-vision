"""
VLM Base Classes and Output Types

Provides abstract base class for all VLM implementations and
standardized output types for detection, OCR, VQA, etc.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image
import numpy as np


@dataclass
class BoundingBox:
    """Bounding box with normalized coordinates [0, 1]"""
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    label: str = ""
    confidence: float = 1.0
    
    def to_xyxy(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """Convert to absolute pixel coordinates"""
        return (
            int(self.x_min * width),
            int(self.y_min * height),
            int(self.x_max * width),
            int(self.y_max * height)
        )
    
    def to_xywh(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """Convert to x, y, width, height format"""
        x1, y1, x2, y2 = self.to_xyxy(width, height)
        return (x1, y1, x2 - x1, y2 - y1)


@dataclass
class Point:
    """Point with normalized coordinates [0, 1]"""
    x: float
    y: float
    label: str = ""
    
    def to_pixel(self, width: int, height: int) -> Tuple[int, int]:
        """Convert to absolute pixel coordinates"""
        return (int(self.x * width), int(self.y * height))


@dataclass
class OCRResult:
    """OCR result with text and optional bounding box"""
    text: str
    bbox: Optional[BoundingBox] = None
    confidence: float = 1.0
    language: str = "en"


@dataclass
class TableResult:
    """Table extraction result"""
    html: str
    bbox: Optional[BoundingBox] = None
    rows: int = 0
    cols: int = 0


@dataclass
class FormulaResult:
    """Mathematical formula result"""
    latex: str
    bbox: Optional[BoundingBox] = None
    confidence: float = 1.0


@dataclass  
class VLMOutput:
    """
    Unified output type for all VLM operations.
    
    Different fields are populated based on the task:
    - Detection: boxes, labels, scores
    - OCR: text, ocr_results
    - VQA: answer, reasoning
    - Captioning: caption
    - Pointing: points
    """
    # Text outputs
    text: str = ""
    answer: str = ""
    caption: str = ""
    reasoning: str = ""
    
    # Detection outputs
    boxes: List[BoundingBox] = field(default_factory=list)
    points: List[Point] = field(default_factory=list)
    
    # OCR outputs
    ocr_results: List[OCRResult] = field(default_factory=list)
    tables: List[TableResult] = field(default_factory=list)
    formulas: List[FormulaResult] = field(default_factory=list)
    
    # Agent outputs
    action: Optional[Dict[str, Any]] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    
    # Metadata
    model_name: str = ""
    task: str = ""
    raw_output: Any = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "text": self.text,
            "answer": self.answer,
            "caption": self.caption,
            "reasoning": self.reasoning,
            "boxes": [
                {"x_min": b.x_min, "y_min": b.y_min, "x_max": b.x_max, 
                 "y_max": b.y_max, "label": b.label, "confidence": b.confidence}
                for b in self.boxes
            ],
            "points": [
                {"x": p.x, "y": p.y, "label": p.label}
                for p in self.points
            ],
            "model_name": self.model_name,
            "task": self.task,
        }


class VLMBase(ABC):
    """
    Abstract base class for Vision Language Models.
    
    All VLM implementations should inherit from this class and
    implement the required methods for their supported tasks.
    """
    
    # Class attributes - override in subclasses
    MODEL_NAME: str = "base"
    HF_MODEL_ID: str = ""
    SUPPORTED_TASKS: List[str] = []
    VRAM_REQUIREMENT_GB: float = 4.0
    
    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        use_4bit: bool = True,
        max_memory: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize VLM.
        
        Args:
            device: Device to load model on ('cuda', 'cpu', 'auto')
            dtype: Data type ('bfloat16', 'float16', 'float32')
            use_4bit: Whether to use 4-bit quantization
            max_memory: Memory constraints for device_map
        """
        self.device = device
        self.dtype = dtype
        self.use_4bit = use_4bit
        self.max_memory = max_memory
        
        self.model = None
        self.processor = None
        self._loaded = False
    
    @abstractmethod
    def load(self) -> None:
        """Load model and processor into memory"""
        pass
    
    def unload(self) -> None:
        """Unload model from memory to free VRAM"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        self._loaded = False
        
        # Force garbage collection
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass
    
    def ensure_loaded(self) -> None:
        """Ensure model is loaded before inference"""
        if not self._loaded:
            self.load()
    
    @abstractmethod
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str,
        **kwargs
    ) -> VLMOutput:
        """
        Run inference on image with prompt.
        
        Args:
            image: Input image (PIL Image, numpy array, or path)
            prompt: Text prompt for the task
            **kwargs: Additional task-specific arguments
            
        Returns:
            VLMOutput with results
        """
        pass
    
    def _load_image(self, image: Union[Image.Image, np.ndarray, str]) -> Image.Image:
        """Convert various image formats to PIL Image"""
        if isinstance(image, str):
            return Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            return Image.fromarray(image).convert("RGB")
        elif isinstance(image, Image.Image):
            return image.convert("RGB")
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
    
    def supports_task(self, task: str) -> bool:
        """Check if model supports a specific task"""
        return task.lower() in [t.lower() for t in self.SUPPORTED_TASKS]
    
    def get_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            "name": self.MODEL_NAME,
            "hf_model_id": self.HF_MODEL_ID,
            "supported_tasks": self.SUPPORTED_TASKS,
            "vram_requirement_gb": self.VRAM_REQUIREMENT_GB,
            "loaded": self._loaded,
            "device": self.device,
            "use_4bit": self.use_4bit,
        }
    
    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return f"<{self.__class__.__name__} ({self.MODEL_NAME}) [{status}]>"


class DetectionMixin:
    """Mixin for models that support object detection"""
    
    def detect(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str,
        threshold: float = 0.3,
    ) -> VLMOutput:
        """
        Detect objects in image based on text prompt.
        
        Args:
            image: Input image
            prompt: Object categories to detect (comma-separated)
            threshold: Confidence threshold
            
        Returns:
            VLMOutput with boxes
        """
        raise NotImplementedError("Subclass must implement detect()")


class CaptionMixin:
    """Mixin for models that support image captioning"""
    
    def caption(
        self,
        image: Union[Image.Image, np.ndarray, str],
        length: str = "normal",
    ) -> VLMOutput:
        """
        Generate caption for image.
        
        Args:
            image: Input image
            length: Caption length ('short', 'normal', 'long')
            
        Returns:
            VLMOutput with caption
        """
        raise NotImplementedError("Subclass must implement caption()")


class VQAMixin:
    """Mixin for models that support visual question answering"""
    
    def query(
        self,
        image: Union[Image.Image, np.ndarray, str],
        question: str,
        reasoning: bool = False,
    ) -> VLMOutput:
        """
        Answer question about image.
        
        Args:
            image: Input image
            question: Question to answer
            reasoning: Whether to include reasoning (chain-of-thought)
            
        Returns:
            VLMOutput with answer
        """
        raise NotImplementedError("Subclass must implement query()")


class PointingMixin:
    """Mixin for models that support object pointing/localization"""
    
    def point(
        self,
        image: Union[Image.Image, np.ndarray, str],
        target: str,
    ) -> VLMOutput:
        """
        Locate specific object in image.
        
        Args:
            image: Input image
            target: Object to locate
            
        Returns:
            VLMOutput with points
        """
        raise NotImplementedError("Subclass must implement point()")


class OCRMixin:
    """Mixin for models that support OCR"""
    
    def ocr(
        self,
        image: Union[Image.Image, np.ndarray, str],
        detect_layout: bool = True,
    ) -> VLMOutput:
        """
        Extract text from image.
        
        Args:
            image: Input image
            detect_layout: Whether to detect document layout
            
        Returns:
            VLMOutput with text and OCR results
        """
        raise NotImplementedError("Subclass must implement ocr()")


class AgentMixin:
    """Mixin for models that support agentic actions"""
    
    def act(
        self,
        image: Union[Image.Image, np.ndarray, str],
        instruction: str,
        history: Optional[List[Dict]] = None,
    ) -> VLMOutput:
        """
        Predict action based on screen and instruction.
        
        Args:
            image: Screenshot or image
            instruction: Task instruction
            history: Previous actions taken
            
        Returns:
            VLMOutput with action
        """
        raise NotImplementedError("Subclass must implement act()")
