"""
Cosmos-Reason2 Model Integration

NVIDIA's Cosmos-Reason2 for physical AI:
- Video understanding with temporal reasoning
- Physical common sense
- Object localization (2D/3D)
- Robotics and embodied reasoning
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import VLMBase, VLMOutput, BoundingBox, VQAMixin

logger = logging.getLogger(__name__)


class CosmosReason(VLMBase, VQAMixin):
    """
    NVIDIA Cosmos-Reason2 Physical AI Model
    
    For physical world understanding:
    - Video/image reasoning
    - Object detection with localization
    - Physical common sense
    - Embodied reasoning
    
    Example:
        cosmos = CosmosReason()
        
        # Physical reasoning
        result = cosmos.query(frames, "Is it safe to cross?", reasoning=True)
        print(result.reasoning)
        print(result.answer)
    """
    
    MODEL_NAME = "cosmos_reason"
    HF_MODEL_ID = "nvidia/Cosmos-Reason2-8B"
    SUPPORTED_TASKS = ["query", "video", "reasoning", "physical_ai", "detection"]
    VRAM_REQUIREMENT_GB = 5.0
    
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
        
        logger.info(f"Loading Cosmos-Reason2 from {self.model_id}")
        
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
        logger.info("Cosmos-Reason2 loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str, List],
        prompt: str = "",
        task: str = "query",
        **kwargs
    ) -> VLMOutput:
        self.ensure_loaded()
        
        if task == "video" and isinstance(image, list):
            return self.query_video(image, prompt, **kwargs)
        else:
            return self.query(image, prompt, **kwargs)
    
    def query(
        self,
        image: Union[Image.Image, np.ndarray, str],
        question: str,
        reasoning: bool = True,
    ) -> VLMOutput:
        """Physical reasoning about image"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        if reasoning:
            prompt = f"Think step by step about the physical situation. {question}"
        else:
            prompt = question
        
        result = self._run_inference(image, prompt)
        
        # Parse thinking/answer
        reasoning_text = ""
        answer = result
        if "<think>" in result:
            import re
            match = re.search(r'<think>(.*?)</think>', result, re.DOTALL)
            if match:
                reasoning_text = match.group(1).strip()
                answer = result.split("</think>")[-1].strip()
        
        return VLMOutput(
            answer=answer,
            reasoning=reasoning_text,
            text=result,
            model_name=self.MODEL_NAME,
            task="query",
        )
    
    def query_video(
        self,
        frames: List[Union[Image.Image, np.ndarray, str]],
        question: str,
        reasoning: bool = True,
    ) -> VLMOutput:
        """Physical reasoning about video frames"""
        self.ensure_loaded()
        
        # Process frames
        images = [self._load_image(f) for f in frames]
        
        # For now, use middle frame for single-image models
        # Full video support depends on model architecture
        mid_frame = images[len(images) // 2]
        
        context = f"This is frame {len(images)//2 + 1} of {len(images)} from a video sequence. "
        return self.query(mid_frame, context + question, reasoning=reasoning)
    
    def _run_inference(self, image: Image.Image, prompt: str) -> str:
        import torch
        
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        
        return self.processor.decode(outputs[0], skip_special_tokens=True)
