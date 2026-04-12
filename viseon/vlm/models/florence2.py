"""
Florence-2 Model Integration

Microsoft's Florence-2 is a unified vision foundation model that excels at:
- Zero-shot object detection
- Open-vocabulary grounding
- Referring expression comprehension
- Image captioning
- OCR

It's extremely efficient (~0.77B parameters) making it perfect for
real-time grounding and detection tasks.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import (
    VLMBase,
    VLMOutput,
    BoundingBox,
    Point,
    OCRResult,
    DetectionMixin,
    CaptionMixin,
    OCRMixin,
)

logger = logging.getLogger(__name__)


class Florence2(VLMBase, DetectionMixin, CaptionMixin, OCRMixin):
    """
    Florence-2 Vision Foundation Model
    
    Unified model for multiple vision tasks:
    - Object detection (zero-shot via text prompts)
    - Grounding (referring expression)
    - Captioning (short, detailed)
    - OCR (text recognition)
    - Segmentation (phrase grounding)
    
    Example:
        florence = Florence2()
        
        # Zero-shot detection
        result = florence.detect(image, "person, car, bicycle")
        for box in result.boxes:
            print(f"{box.label}: {box.confidence:.2f}")
        
        # Grounding
        result = florence("Where is the red car?", image)
        
        # Caption
        result = florence.caption(image, length="detailed")
        print(result.caption)
    """
    
    MODEL_NAME = "florence2"
    HF_MODEL_ID = "microsoft/Florence-2-large"
    SUPPORTED_TASKS = [
        "detect", "grounding", "caption", "ocr", 
        "phrase_grounding", "region_to_category",
        "referring_expression"
    ]
    VRAM_REQUIREMENT_GB = 1.0
    
    # Florence-2 task prompts
    TASK_PROMPTS = {
        "caption": "<CAPTION>",
        "detailed_caption": "<DETAILED_CAPTION>",
        "more_detailed_caption": "<MORE_DETAILED_CAPTION>",
        "object_detection": "<OD>",
        "dense_region_caption": "<DENSE_REGION_CAPTION>",
        "region_proposal": "<REGION_PROPOSAL>",
        "caption_to_phrase_grounding": "<CAPTION_TO_PHRASE_GROUNDING>",
        "referring_expression": "<REFERRING_EXPRESSION_SEGMENTATION>",
        "open_vocab_detection": "<OPEN_VOCABULARY_DETECTION>",
        "ocr": "<OCR>",
        "ocr_with_region": "<OCR_WITH_REGION>",
    }
    
    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        use_4bit: bool = False,  # Florence-2 is small enough without 4-bit
        max_memory: Optional[Dict[str, str]] = None,
        model_id: Optional[str] = None,
    ):
        super().__init__(device, dtype, use_4bit, max_memory)
        self.model_id = model_id or self.HF_MODEL_ID
    
    def load(self) -> None:
        """Load Florence-2 model and processor"""
        if self._loaded:
            return
        
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM
        
        logger.info(f"Loading Florence-2 from {self.model_id}")
        
        # Determine dtype
        if self.dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif self.dtype == "float16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
        
        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True
        )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch_dtype,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True
        )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        self._loaded = True
        logger.info("Florence-2 loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "caption",
        **kwargs
    ) -> VLMOutput:
        """
        Run Florence-2 inference.
        
        Args:
            image: Input image
            prompt: Text prompt (for grounding tasks)
            task: Task type (caption, detect, grounding, ocr, etc.)
            
        Returns:
            VLMOutput with results
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        # Map task to Florence prompt
        if task in self.TASK_PROMPTS:
            task_prompt = self.TASK_PROMPTS[task]
        elif task == "detect":
            task_prompt = self.TASK_PROMPTS["object_detection"]
        elif task == "detailed_caption":
            task_prompt = self.TASK_PROMPTS["more_detailed_caption"]
        else:
            task_prompt = self.TASK_PROMPTS.get(task, "<CAPTION>")
        
        # Add user prompt for grounding tasks
        if prompt and task in ["grounding", "caption_to_phrase_grounding"]:
            task_prompt = f"<CAPTION_TO_PHRASE_GROUNDING>{prompt}"
        elif prompt and "open_vocab" in task:
            task_prompt = f"<OPEN_VOCABULARY_DETECTION>{prompt}"
        
        # Run inference
        result = self._run_inference(image, task_prompt)
        
        # Parse output based on task
        return self._parse_output(result, task, image.size)
    
    def _run_inference(
        self, 
        image: Image.Image, 
        task_prompt: str
    ) -> Dict[str, Any]:
        """Run model inference"""
        import torch
        
        inputs = self.processor(
            text=task_prompt,
            images=image,
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
            )
        
        # Decode
        generated_text = self.processor.batch_decode(
            generated_ids, 
            skip_special_tokens=False
        )[0]
        
        # Post-process using Florence's built-in parser
        parsed = self.processor.post_process_generation(
            generated_text,
            task=task_prompt.split(">")[0] + ">" if ">" in task_prompt else task_prompt,
            image_size=image.size
        )
        
        return parsed
    
    def _parse_output(
        self, 
        result: Dict[str, Any], 
        task: str,
        image_size: Tuple[int, int]
    ) -> VLMOutput:
        """Parse Florence output into VLMOutput"""
        width, height = image_size
        output = VLMOutput(model_name=self.MODEL_NAME, task=task, raw_output=result)
        
        # Handle different output formats
        for key, value in result.items():
            if "caption" in key.lower() or isinstance(value, str):
                if isinstance(value, str):
                    output.caption = value
                    output.text = value
                continue
            
            if isinstance(value, dict):
                # Detection/grounding format: {"bboxes": [...], "labels": [...]}
                if "bboxes" in value:
                    bboxes = value.get("bboxes", [])
                    labels = value.get("labels", ["object"] * len(bboxes))
                    
                    for bbox, label in zip(bboxes, labels):
                        if len(bbox) == 4:
                            x1, y1, x2, y2 = bbox
                            output.boxes.append(BoundingBox(
                                x_min=x1 / width,
                                y_min=y1 / height,
                                x_max=x2 / width,
                                y_max=y2 / height,
                                label=label,
                                confidence=1.0
                            ))
                
                # OCR format
                if "quad_boxes" in value or "labels" in value:
                    labels = value.get("labels", [])
                    for text in labels:
                        if isinstance(text, str):
                            output.ocr_results.append(OCRResult(text=text))
        
        return output
    
    def detect(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        threshold: float = 0.3,
    ) -> VLMOutput:
        """
        Detect objects in image.
        
        Args:
            image: Input image
            prompt: Object categories to detect (e.g., "person, car, dog")
                   If empty, detects all objects
            threshold: Confidence threshold (not used for Florence-2)
            
        Returns:
            VLMOutput with detection boxes
        """
        if prompt:
            # Open vocabulary detection
            return self(image, prompt=prompt, task="open_vocab_detection")
        else:
            # General object detection
            return self(image, task="detect")
    
    def caption(
        self,
        image: Union[Image.Image, np.ndarray, str],
        length: str = "normal",
    ) -> VLMOutput:
        """
        Generate image caption.
        
        Args:
            image: Input image
            length: 'short', 'normal', or 'long'/'detailed'
            
        Returns:
            VLMOutput with caption
        """
        task_map = {
            "short": "caption",
            "normal": "detailed_caption",
            "long": "more_detailed_caption",
            "detailed": "more_detailed_caption",
        }
        task = task_map.get(length, "detailed_caption")
        return self(image, task=task)
    
    def ground(
        self,
        image: Union[Image.Image, np.ndarray, str],
        phrase: str,
    ) -> VLMOutput:
        """
        Ground a phrase in the image (find bounding boxes for described objects).
        
        Args:
            image: Input image
            phrase: Text description of object(s) to find
            
        Returns:
            VLMOutput with grounded boxes
        """
        return self(image, prompt=phrase, task="caption_to_phrase_grounding")
    
    def ocr(
        self,
        image: Union[Image.Image, np.ndarray, str],
        detect_layout: bool = True,
    ) -> VLMOutput:
        """
        Extract text from image.
        
        Args:
            image: Input image
            detect_layout: If True, returns text with bounding boxes
            
        Returns:
            VLMOutput with OCR results
        """
        task = "ocr_with_region" if detect_layout else "ocr"
        return self(image, task=task)
    
    def describe_region(
        self,
        image: Union[Image.Image, np.ndarray, str],
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> VLMOutput:
        """
        Describe regions in image.
        
        Args:
            image: Input image
            bbox: Optional specific region (x1, y1, x2, y2) to describe
            
        Returns:
            VLMOutput with region descriptions
        """
        return self(image, task="dense_region_caption")
