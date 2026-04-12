"""
Moondream3 Model Integration

Moondream3 is a highly efficient VLM with MoE architecture:
- 9B total parameters, only 2B active at inference
- Excellent for VQA, captioning, and object localization
- Supports text queries, pointing, and detection
- Very efficient for real-world deployment

Key capabilities:
- Query: Answer questions about images
- Caption: Generate image descriptions
- Point: Locate objects by returning (x, y) coordinates
- Detect: Find all instances of objects with bounding boxes
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import (
    VLMBase,
    VLMOutput,
    BoundingBox,
    Point,
    VQAMixin,
    CaptionMixin,
    PointingMixin,
    DetectionMixin,
)

logger = logging.getLogger(__name__)


class Moondream3(VLMBase, VQAMixin, CaptionMixin, PointingMixin, DetectionMixin):
    """
    Moondream3 Vision Language Model
    
    A highly efficient MoE-based VLM (9B total, 2B active) that excels at:
    - Visual Question Answering
    - Image Captioning
    - Object Pointing (localization)
    - Object Detection
    
    Example:
        moon = Moondream3()
        
        # Visual QA
        result = moon.query(image, "What color is the car?")
        print(result.answer)
        
        # Caption
        result = moon.caption(image, length="long")
        print(result.caption)
        
        # Point to object
        result = moon.point(image, "the person in red")
        for pt in result.points:
            print(f"Found at ({pt.x}, {pt.y})")
        
        # Detect objects
        result = moon.detect(image, "person")
        for box in result.boxes:
            print(f"{box.label} at {box.x_min:.2f}, {box.y_min:.2f}")
    """
    
    MODEL_NAME = "moondream3"
    HF_MODEL_ID = "moondream/moondream3-preview"
    SUPPORTED_TASKS = ["query", "caption", "point", "detect"]
    VRAM_REQUIREMENT_GB = 4.0  # With 4-bit quantization
    
    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        use_4bit: bool = True,
        max_memory: Optional[Dict[str, str]] = None,
        model_id: Optional[str] = None,
    ):
        super().__init__(device, dtype, use_4bit, max_memory)
        self.model_id = model_id or self.HF_MODEL_ID
    
    def load(self) -> None:
        """Load Moondream3 model"""
        if self._loaded:
            return
        
        logger.info(f"Loading Moondream3 from {self.model_id}")
        
        try:
            import torch
            # Moondream uses its own loading method
            import moondream as md
            
            if self.use_4bit:
                # Use 4-bit quantized loading if available
                self.model = md.VL(
                    model_name=self.model_id,
                    device=self.device
                )
            else:
                self.model = md.VL(
                    model_name=self.model_id,
                    device=self.device
                )
            
            self._loaded = True
            logger.info("Moondream3 loaded successfully")
            
        except ImportError:
            # Fallback to transformers loading
            logger.info("moondream package not found, using transformers")
            self._load_with_transformers()
    
    def _load_with_transformers(self) -> None:
        """Load using transformers library"""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        
        # Determine dtype
        if self.dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif self.dtype == "float16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
        
        # Setup quantization
        if self.use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs = {"quantization_config": quantization_config}
        else:
            load_kwargs = {"torch_dtype": torch_dtype}
        
        # Load tokenizer
        self.processor = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=True
        )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True,
            **load_kwargs
        )
        
        self.model.eval()
        self._loaded = True
        logger.info("Moondream3 loaded via transformers")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "query",
        **kwargs
    ) -> VLMOutput:
        """
        Run Moondream3 inference.
        
        Args:
            image: Input image
            prompt: Text prompt/question
            task: Task type (query, caption, point, detect)
            
        Returns:
            VLMOutput with results
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        if task == "caption":
            return self.caption(image, **kwargs)
        elif task == "point":
            return self.point(image, prompt, **kwargs)
        elif task == "detect":
            return self.detect(image, prompt, **kwargs)
        else:
            return self.query(image, prompt, **kwargs)
    
    def query(
        self,
        image: Union[Image.Image, np.ndarray, str],
        question: str,
        reasoning: bool = False,
    ) -> VLMOutput:
        """
        Answer a question about the image.
        
        Args:
            image: Input image
            question: Question to answer
            reasoning: Whether to include reasoning (not supported yet)
            
        Returns:
            VLMOutput with answer
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        try:
            # Try native moondream interface
            if hasattr(self.model, 'query'):
                answer = self.model.query(image, question)
                result = answer if isinstance(answer, str) else answer.get("answer", str(answer))
            else:
                result = self._query_with_transformers(image, question)
                
            return VLMOutput(
                answer=result,
                text=result,
                model_name=self.MODEL_NAME,
                task="query",
            )
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return VLMOutput(
                answer=f"Error: {str(e)}",
                model_name=self.MODEL_NAME,
                task="query",
            )
    
    def _query_with_transformers(self, image: Image.Image, question: str) -> str:
        """Query using transformers interface"""
        import torch
        
        # Build prompt
        prompt = f"<image>\nUser: {question}\nAssistant:"
        
        # Process inputs
        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
            )
        
        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer after "Assistant:"
        if "Assistant:" in response:
            response = response.split("Assistant:")[-1].strip()
        
        return response
    
    def caption(
        self,
        image: Union[Image.Image, np.ndarray, str],
        length: str = "normal",
    ) -> VLMOutput:
        """
        Generate image caption.
        
        Args:
            image: Input image
            length: Caption length ('short', 'normal', 'long')
            
        Returns:
            VLMOutput with caption
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        try:
            # Native moondream interface
            if hasattr(self.model, 'caption'):
                if length == "short":
                    caption = self.model.caption(image, length="short")
                else:
                    caption = self.model.caption(image, length="long" if length == "long" else "normal")
                result = caption if isinstance(caption, str) else caption.get("caption", str(caption))
            else:
                # Transformers fallback
                prompt = {
                    "short": "Describe this image briefly in one sentence.",
                    "normal": "Describe this image in detail.",
                    "long": "Provide a comprehensive and detailed description of this image.",
                }.get(length, "Describe this image.")
                
                result = self._query_with_transformers(image, prompt)
            
            return VLMOutput(
                caption=result,
                text=result,
                model_name=self.MODEL_NAME,
                task="caption",
            )
        except Exception as e:
            logger.error(f"Caption failed: {e}")
            return VLMOutput(
                caption=f"Error: {str(e)}",
                model_name=self.MODEL_NAME,
                task="caption",
            )
    
    def point(
        self,
        image: Union[Image.Image, np.ndarray, str],
        target: str,
    ) -> VLMOutput:
        """
        Locate an object in the image by returning center point(s).
        
        Args:
            image: Input image
            target: Object to locate (e.g., "the red car", "person on the left")
            
        Returns:
            VLMOutput with points
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        try:
            # Native moondream interface
            if hasattr(self.model, 'point'):
                points_raw = self.model.point(image, target)
                points = self._parse_points(points_raw, image.size)
            else:
                # Transformers fallback - ask for coordinates
                prompt = f"Point to {target}. Return the normalized (x, y) coordinates between 0 and 1."
                response = self._query_with_transformers(image, prompt)
                points = self._extract_coordinates(response, image.size)
            
            return VLMOutput(
                points=points,
                model_name=self.MODEL_NAME,
                task="point",
            )
        except Exception as e:
            logger.error(f"Point failed: {e}")
            return VLMOutput(
                points=[],
                model_name=self.MODEL_NAME,
                task="point",
            )
    
    def detect(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str,
        threshold: float = 0.3,
    ) -> VLMOutput:
        """
        Detect all instances of objects matching prompt.
        
        Args:
            image: Input image
            prompt: Object class to detect
            threshold: Confidence threshold
            
        Returns:
            VLMOutput with bounding boxes
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        try:
            # Native moondream interface
            if hasattr(self.model, 'detect'):
                detections = self.model.detect(image, prompt)
                boxes = self._parse_detections(detections, prompt, image.size)
            else:
                # Transformers fallback
                question = f"Detect all {prompt} in this image. Return bounding boxes as [x1, y1, x2, y2] normalized coordinates."
                response = self._query_with_transformers(image, question)
                boxes = self._extract_boxes(response, prompt, image.size)
            
            return VLMOutput(
                boxes=boxes,
                model_name=self.MODEL_NAME,
                task="detect",
            )
        except Exception as e:
            logger.error(f"Detect failed: {e}")
            return VLMOutput(
                boxes=[],
                model_name=self.MODEL_NAME,
                task="detect",
            )
    
    def _parse_points(self, raw_points: Any, image_size: Tuple[int, int]) -> List[Point]:
        """Parse points from moondream output"""
        width, height = image_size
        points = []
        
        if isinstance(raw_points, list):
            for pt in raw_points:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    x, y = pt[0], pt[1]
                    # Normalize if not already
                    if x > 1: x /= width
                    if y > 1: y /= height
                    points.append(Point(x=x, y=y))
                elif isinstance(pt, dict):
                    x = pt.get("x", 0)
                    y = pt.get("y", 0)
                    if x > 1: x /= width
                    if y > 1: y /= height
                    points.append(Point(x=x, y=y))
        
        return points
    
    def _parse_detections(
        self, 
        detections: Any, 
        label: str,
        image_size: Tuple[int, int]
    ) -> List[BoundingBox]:
        """Parse detections from moondream output"""
        width, height = image_size
        boxes = []
        
        if isinstance(detections, list):
            for det in detections:
                if isinstance(det, dict):
                    bbox = det.get("bbox", det.get("box", []))
                    if len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        # Normalize if not already
                        if x1 > 1: x1 /= width
                        if y1 > 1: y1 /= height
                        if x2 > 1: x2 /= width
                        if y2 > 1: y2 /= height
                        boxes.append(BoundingBox(
                            x_min=x1, y_min=y1, x_max=x2, y_max=y2,
                            label=det.get("label", label),
                            confidence=det.get("confidence", 1.0)
                        ))
                elif isinstance(det, (list, tuple)) and len(det) == 4:
                    x1, y1, x2, y2 = det
                    if x1 > 1: x1 /= width
                    if y1 > 1: y1 /= height
                    if x2 > 1: x2 /= width
                    if y2 > 1: y2 /= height
                    boxes.append(BoundingBox(
                        x_min=x1, y_min=y1, x_max=x2, y_max=y2,
                        label=label,
                        confidence=1.0
                    ))
        
        return boxes
    
    def _extract_coordinates(self, text: str, image_size: Tuple[int, int]) -> List[Point]:
        """Extract coordinates from text response"""
        points = []
        
        # Match patterns like (0.5, 0.3) or [0.5, 0.3]
        pattern = r'[\(\[]?\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*[\)\]]?'
        matches = re.findall(pattern, text)
        
        for x_str, y_str in matches:
            try:
                x, y = float(x_str), float(y_str)
                # Normalize if not already
                if x > 1:
                    x /= image_size[0]
                if y > 1:
                    y /= image_size[1]
                if 0 <= x <= 1 and 0 <= y <= 1:
                    points.append(Point(x=x, y=y))
            except ValueError:
                continue
        
        return points
    
    def _extract_boxes(
        self, 
        text: str, 
        label: str,
        image_size: Tuple[int, int]
    ) -> List[BoundingBox]:
        """Extract bounding boxes from text response"""
        boxes = []
        
        # Match patterns like [0.1, 0.2, 0.5, 0.6]
        pattern = r'\[\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\]'
        matches = re.findall(pattern, text)
        
        width, height = image_size
        for match in matches:
            try:
                coords = [float(c) for c in match]
                x1, y1, x2, y2 = coords
                # Normalize if not already
                if x1 > 1: x1 /= width
                if y1 > 1: y1 /= height
                if x2 > 1: x2 /= width
                if y2 > 1: y2 /= height
                
                if 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
                    boxes.append(BoundingBox(
                        x_min=x1, y_min=y1, x_max=x2, y_max=y2,
                        label=label,
                        confidence=1.0
                    ))
            except ValueError:
                continue
        
        return boxes
