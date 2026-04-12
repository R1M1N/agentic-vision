"""
Fara-7B Model Integration

Microsoft's Fara-7B is an agentic model designed for:
- Computer use and GUI automation
- Web navigation and automation
- Desktop application control
- Screenshot understanding and action prediction

This model can understand screen content and predict
appropriate actions (click, type, scroll, etc.)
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
    AgentMixin,
)

logger = logging.getLogger(__name__)


class Fara(VLMBase, AgentMixin):
    """
    Microsoft Fara-7B GUI Agent Model
    
    Agentic model for computer use tasks:
    - Screen understanding
    - Action prediction (click, type, scroll)
    - Web automation
    - GUI element grounding
    
    Example:
        fara = Fara()
        
        # Predict action from screenshot
        result = fara.act(screenshot, "Click on the search button")
        print(result.action)  # {'action': 'click', 'x': 0.5, 'y': 0.3}
        
        # Understand screen content
        result = fara.understand(screenshot)
        print(result.text)  # Description of screen elements
    """
    
    MODEL_NAME = "fara"
    HF_MODEL_ID = "microsoft/Fara-7B"
    SUPPORTED_TASKS = ["gui", "computer_use", "web_automation", "agent", "grounding"]
    VRAM_REQUIREMENT_GB = 4.0  # With 4-bit quantization
    
    # Action types this model can predict
    ACTION_TYPES = [
        "click", "double_click", "right_click",
        "type", "press", "scroll",
        "drag", "hover", "wait"
    ]
    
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
        """Load Fara model"""
        if self._loaded:
            return
        
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
        
        logger.info(f"Loading Fara from {self.model_id}")
        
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
        
        # Load processor
        self.processor = AutoProcessor.from_pretrained(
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
        logger.info("Fara loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "agent",
        **kwargs
    ) -> VLMOutput:
        """
        Run Fara inference.
        
        Args:
            image: Screenshot or UI image
            prompt: Instruction or task description
            task: Task type (agent, grounding, understand)
            
        Returns:
            VLMOutput with action or analysis
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        if task == "grounding":
            return self.ground(image, prompt)
        elif task == "understand":
            return self.understand(image)
        else:
            return self.act(image, prompt, **kwargs)
    
    def act(
        self,
        image: Union[Image.Image, np.ndarray, str],
        instruction: str,
        history: Optional[List[Dict]] = None,
    ) -> VLMOutput:
        """
        Predict action based on screenshot and instruction.
        
        Args:
            image: Screenshot
            instruction: Task to perform (e.g., "Click the submit button")
            history: Previous actions taken
            
        Returns:
            VLMOutput with action dict
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        # Build prompt for action prediction
        prompt = self._build_action_prompt(instruction, history)
        
        # Run inference
        result = self._run_inference(image, prompt)
        
        # Parse action from result
        action = self._parse_action(result, image.size)
        
        return VLMOutput(
            text=result,
            action=action,
            model_name=self.MODEL_NAME,
            task="agent",
            raw_output=result
        )
    
    def ground(
        self,
        image: Union[Image.Image, np.ndarray, str],
        element: str,
    ) -> VLMOutput:
        """
        Find UI element in screenshot.
        
        Args:
            image: Screenshot
            element: Element to find (e.g., "search button", "text input")
            
        Returns:
            VLMOutput with element location
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = f"Locate the {element} in this screenshot. Return the bounding box coordinates."
        result = self._run_inference(image, prompt)
        
        # Parse coordinates
        boxes = self._parse_boxes(result, image.size)
        
        return VLMOutput(
            boxes=boxes,
            text=result,
            model_name=self.MODEL_NAME,
            task="grounding",
        )
    
    def understand(
        self,
        image: Union[Image.Image, np.ndarray, str],
    ) -> VLMOutput:
        """
        Understand screen content and describe UI elements.
        
        Args:
            image: Screenshot
            
        Returns:
            VLMOutput with screen description
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = "Describe the UI elements visible in this screenshot, including buttons, text fields, menus, and other interactive elements."
        result = self._run_inference(image, prompt)
        
        return VLMOutput(
            text=result,
            caption=result,
            model_name=self.MODEL_NAME,
            task="understand",
        )
    
    def _build_action_prompt(
        self, 
        instruction: str, 
        history: Optional[List[Dict]] = None
    ) -> str:
        """Build prompt for action prediction"""
        prompt_parts = [
            "You are a computer use assistant that can see the screen and perform actions.",
            f"Task: {instruction}",
        ]
        
        if history:
            prompt_parts.append("\nPrevious actions:")
            for i, action in enumerate(history[-5:], 1):  # Last 5 actions
                action_str = f"- {action.get('action', 'unknown')}"
                if 'x' in action and 'y' in action:
                    action_str += f" at ({action['x']:.2f}, {action['y']:.2f})"
                if 'text' in action:
                    action_str += f": '{action['text']}'"
                prompt_parts.append(action_str)
        
        prompt_parts.append(
            "\nWhat action should be performed next? "
            "Respond with: action_type, x_coordinate, y_coordinate, [optional text]"
        )
        
        return "\n".join(prompt_parts)
    
    def _run_inference(self, image: Image.Image, prompt: str) -> str:
        """Run model inference"""
        import torch
        
        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )
        
        result = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the prompt from output if echoed
        if prompt in result:
            result = result.split(prompt)[-1].strip()
        
        return result
    
    def _parse_action(
        self, 
        text: str, 
        image_size: Tuple[int, int]
    ) -> Dict[str, Any]:
        """Parse action from model output"""
        import re
        
        action = {"action": "none", "x": 0.5, "y": 0.5}
        
        text_lower = text.lower()
        
        # Detect action type
        for action_type in self.ACTION_TYPES:
            if action_type in text_lower:
                action["action"] = action_type
                break
        
        # Extract coordinates
        # Match patterns like (0.5, 0.3) or x=0.5 y=0.3 or coordinates: 0.5, 0.3
        coord_patterns = [
            r'[\(\[]?\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*[\)\]]?',
            r'x\s*[=:]\s*(\d+\.?\d*)\s*y\s*[=:]\s*(\d+\.?\d*)',
        ]
        
        for pattern in coord_patterns:
            matches = re.findall(pattern, text)
            if matches:
                try:
                    x, y = float(matches[0][0]), float(matches[0][1])
                    # Normalize if needed
                    if x > 1:
                        x /= image_size[0]
                    if y > 1:
                        y /= image_size[1]
                    action["x"] = x
                    action["y"] = y
                    break
                except ValueError:
                    continue
        
        # Extract text for type action
        if action["action"] == "type":
            # Look for quoted text
            quote_match = re.search(r'["\']([^"\']+)["\']', text)
            if quote_match:
                action["text"] = quote_match.group(1)
        
        # Extract key for press action
        if action["action"] == "press":
            key_match = re.search(r'press\s+(\w+)', text_lower)
            if key_match:
                action["key"] = key_match.group(1)
        
        return action
    
    def _parse_boxes(
        self, 
        text: str, 
        image_size: Tuple[int, int]
    ) -> List[BoundingBox]:
        """Parse bounding boxes from text"""
        import re
        
        boxes = []
        width, height = image_size
        
        # Match [x1, y1, x2, y2] patterns
        pattern = r'\[\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\s*\]'
        matches = re.findall(pattern, text)
        
        for match in matches:
            try:
                x1, y1, x2, y2 = [float(c) for c in match]
                # Normalize if needed
                if x1 > 1: x1 /= width
                if y1 > 1: y1 /= height
                if x2 > 1: x2 /= width
                if y2 > 1: y2 /= height
                
                if 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
                    boxes.append(BoundingBox(
                        x_min=x1, y_min=y1, x_max=x2, y_max=y2,
                        label="element",
                        confidence=1.0
                    ))
            except ValueError:
                continue
        
        return boxes
