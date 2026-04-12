"""
Jina-VLM Model Integration

Jina AI's multilingual VLM:
- 29 language support
- Visual QA
- Multilingual retrieval
"""

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from ..base import VLMBase, VLMOutput, VQAMixin

logger = logging.getLogger(__name__)


class JinaVLM(VLMBase, VQAMixin):
    """
    Jina VLM Multilingual Model
    
    Features:
    - 29 language support
    - Cross-lingual VQA
    - Multilingual retrieval
    
    Example:
        jina = JinaVLM()
        result = jina.query(image, "这是什么?")  # Chinese
        print(result.answer)
    """
    
    MODEL_NAME = "jina_vlm"
    HF_MODEL_ID = "jinaai/jina-vlm"
    SUPPORTED_TASKS = ["query", "multilingual", "retrieval"]
    VRAM_REQUIREMENT_GB = 2.0
    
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
        
        logger.info(f"Loading Jina-VLM from {self.model_id}")
        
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
        logger.info("Jina-VLM loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "query",
        **kwargs
    ) -> VLMOutput:
        self.ensure_loaded()
        return self.query(image, prompt, **kwargs)
    
    def query(self, image: Union[Image.Image, np.ndarray, str], question: str, reasoning: bool = False) -> VLMOutput:
        """Multilingual visual Q&A"""
        self.ensure_loaded()
        image = self._load_image(image)
        result = self._run_inference(image, question)
        return VLMOutput(answer=result, text=result, model_name=self.MODEL_NAME, task="query")
    
    def _run_inference(self, image: Image.Image, prompt: str) -> str:
        import torch
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
        return self.processor.decode(outputs[0], skip_special_tokens=True)
