"""
MiniCPM-V Model Integration

OpenBMB's MiniCPM-V for multi-image/video understanding:
- Multi-image reasoning
- Video understanding
- OCR and document parsing
- General VQA
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import VLMBase, VLMOutput, VQAMixin, CaptionMixin, OCRMixin

logger = logging.getLogger(__name__)


class MiniCPMV(VLMBase, VQAMixin, CaptionMixin, OCRMixin):
    """
    MiniCPM-V Multi-Image VLM
    
    Strong capabilities for:
    - Multi-image comparison/reasoning
    - Video frame analysis
    - OCR and document understanding
    - General visual Q&A
    
    Example:
        cpm = MiniCPMV()
        
        # Multi-image query
        result = cpm.query([img1, img2], "What's different between these images?")
        
        # Video understanding
        result = cpm.query_video(frames, "Describe what's happening")
    """
    
    MODEL_NAME = "minicpm_v"
    HF_MODEL_ID = "openbmb/MiniCPM-o-2_6-int4"
    SUPPORTED_TASKS = ["query", "video", "multi_image", "ocr", "caption"]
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
        from transformers import AutoProcessor, AutoModel
        
        logger.info(f"Loading MiniCPM-V from {self.model_id}")
        
        torch_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float16
        
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        
        # MiniCPM-V uses AutoModel, not AutoModelForCausalLM for some versions
        try:
            self.model = AutoModel.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype,
                device_map=self.device if self.device != "cpu" else None,
                trust_remote_code=True,
            )
        except Exception:
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype,
                device_map=self.device if self.device != "cpu" else None,
                trust_remote_code=True,
            )
        
        self.model.eval()
        self._loaded = True
        logger.info("MiniCPM-V loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str, List],
        prompt: str = "",
        task: str = "query",
        **kwargs
    ) -> VLMOutput:
        self.ensure_loaded()
        
        if isinstance(image, list):
            return self.query_multi(image, prompt)
        elif task == "ocr":
            return self.ocr(image, **kwargs)
        elif task == "caption":
            return self.caption(image, **kwargs)
        else:
            return self.query(image, prompt, **kwargs)
    
    def query(
        self,
        image: Union[Image.Image, np.ndarray, str],
        question: str,
        reasoning: bool = False,
    ) -> VLMOutput:
        self.ensure_loaded()
        image = self._load_image(image)
        
        result = self._run_inference([image], question)
        
        return VLMOutput(
            answer=result,
            text=result,
            model_name=self.MODEL_NAME,
            task="query",
        )
    
    def query_multi(
        self,
        images: List[Union[Image.Image, np.ndarray, str]],
        question: str,
    ) -> VLMOutput:
        """Query about multiple images"""
        self.ensure_loaded()
        images = [self._load_image(img) for img in images]
        
        result = self._run_inference(images, question)
        
        return VLMOutput(
            answer=result,
            text=result,
            model_name=self.MODEL_NAME,
            task="multi_image",
        )
    
    def caption(
        self,
        image: Union[Image.Image, np.ndarray, str],
        length: str = "normal",
    ) -> VLMOutput:
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompts = {
            "short": "Describe this image briefly.",
            "normal": "Describe this image.",
            "long": "Provide a detailed description of this image.",
        }
        result = self._run_inference([image], prompts.get(length, prompts["normal"]))
        
        return VLMOutput(caption=result, text=result, model_name=self.MODEL_NAME, task="caption")
    
    def ocr(
        self,
        image: Union[Image.Image, np.ndarray, str],
        detect_layout: bool = True,
    ) -> VLMOutput:
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = "Extract all text from this image." if not detect_layout else "Extract text preserving document layout."
        result = self._run_inference([image], prompt)
        
        from ..base import OCRResult
        return VLMOutput(
            text=result,
            ocr_results=[OCRResult(text=result)],
            model_name=self.MODEL_NAME,
            task="ocr",
        )
    
    def _run_inference(self, images: List[Image.Image], prompt: str) -> str:
        import torch
        
        # MiniCPM-V chat interface
        if hasattr(self.model, 'chat'):
            messages = [{"role": "user", "content": [*images, prompt]}]
            result = self.model.chat(images=images, msgs=messages, tokenizer=self.processor)
            return result if isinstance(result, str) else result[0]
        
        # Fallback to standard generate
        inputs = self.processor(text=prompt, images=images, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        
        return self.processor.decode(outputs[0], skip_special_tokens=True)
