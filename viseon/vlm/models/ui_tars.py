"""
UI-TARS Model Integration

ByteDance's UI-TARS for GUI understanding:
- Screen element grounding
- UI action prediction
- Game playing
- Computer use
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import VLMBase, VLMOutput, BoundingBox, AgentMixin

logger = logging.getLogger(__name__)


class UITARS(VLMBase, AgentMixin):
    """
    UI-TARS Screen Understanding Model
    
    For GUI understanding and automation:
    - Element grounding (find UI elements)
    - Action prediction
    - Screen description
    
    Example:
        tars = UITARS()
        
        # Find element
        result = tars.ground(screenshot, "login button")
        print(result.boxes)
        
        # Predict action
        result = tars.act(screenshot, "Click submit")
        print(result.action)
    """
    
    MODEL_NAME = "ui_tars"
    HF_MODEL_ID = "ByteDance-Seed/UI-TARS-1.5-7B"
    SUPPORTED_TASKS = ["gui", "grounding", "agent", "screen_understanding"]
    VRAM_REQUIREMENT_GB = 4.0
    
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
        if self._loaded:
            return
        
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
        
        logger.info(f"Loading UI-TARS from {self.model_id}")
        
        torch_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float16
        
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
        
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True,
            **load_kwargs
        )
        self.model.eval()
        self._loaded = True
        logger.info("UI-TARS loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "agent",
        **kwargs
    ) -> VLMOutput:
        self.ensure_loaded()
        
        if task == "grounding":
            return self.ground(image, prompt)
        else:
            return self.act(image, prompt, **kwargs)
    
    def ground(self, image: Union[Image.Image, np.ndarray, str], element: str) -> VLMOutput:
        """Find UI element in screenshot"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = f"Locate the {element}. Return bounding box coordinates."
        result = self._run_inference(image, prompt)
        boxes = self._parse_boxes(result, image.size)
        
        return VLMOutput(boxes=boxes, text=result, model_name=self.MODEL_NAME, task="grounding")
    
    def act(
        self,
        image: Union[Image.Image, np.ndarray, str],
        instruction: str,
        history: Optional[List[Dict]] = None,
    ) -> VLMOutput:
        """Predict action from screenshot"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = f"Task: {instruction}\nWhat action should be performed?"
        result = self._run_inference(image, prompt)
        action = self._parse_action(result, image.size)
        
        return VLMOutput(action=action, text=result, model_name=self.MODEL_NAME, task="agent")
    
    def _run_inference(self, image: Image.Image, prompt: str) -> str:
        import torch
        
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        
        return self.processor.decode(outputs[0], skip_special_tokens=True)
    
    def _parse_boxes(self, text: str, image_size: Tuple[int, int]) -> List[BoundingBox]:
        import re
        boxes = []
        w, h = image_size
        
        pattern = r'\[\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\]'
        for match in re.findall(pattern, text):
            x1, y1, x2, y2 = [float(c) for c in match]
            if x1 > 1: x1, y1, x2, y2 = x1/w, y1/h, x2/w, y2/h
            if 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
                boxes.append(BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2, label="element"))
        return boxes
    
    def _parse_action(self, text: str, image_size: Tuple[int, int]) -> Dict[str, Any]:
        import re
        
        action = {"action": "none", "x": 0.5, "y": 0.5}
        text_lower = text.lower()
        
        for act in ["click", "double_click", "type", "scroll", "press", "drag"]:
            if act in text_lower:
                action["action"] = act
                break
        
        coords = re.findall(r'[\(\[]?\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*[\)\]]?', text)
        if coords:
            x, y = float(coords[0][0]), float(coords[0][1])
            if x > 1: x /= image_size[0]
            if y > 1: y /= image_size[1]
            action["x"], action["y"] = x, y
        
        return action
