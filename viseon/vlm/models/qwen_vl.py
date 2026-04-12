"""
QwenVL Model Integration

Qwen Vision-Language models:
- Qwen2.5-VL-3B-Instruct: General VLM for VQA, captioning, OCR
- Qwen3-VL-4B-Thinking: Advanced reasoning with chain-of-thought

Both support 4-bit quantization for efficient deployment.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import (
    VLMBase,
    VLMOutput,
    BoundingBox,
    VQAMixin,
    CaptionMixin,
    OCRMixin,
)

logger = logging.getLogger(__name__)


class QwenVL(VLMBase, VQAMixin, CaptionMixin, OCRMixin):
    """
    Qwen Vision-Language Model
    
    Supports both Qwen2.5-VL and Qwen3-VL variants:
    - VQA: Answer questions about images
    - Captioning: Generate descriptions
    - OCR: Text extraction
    - Reasoning: Chain-of-thought (Qwen3-VL-Thinking)
    
    Example:
        qwen = QwenVL()  # Default: Qwen2.5-VL-3B
        
        # VQA
        result = qwen.query(image, "What is shown in this image?")
        print(result.answer)
        
        # Reasoning (with Qwen3-VL-Thinking)
        qwen_think = QwenVL(model_variant="thinking")
        result = qwen_think.query(image, "Count all the red objects", reasoning=True)
        print(result.reasoning)  # Chain-of-thought
        print(result.answer)     # Final answer
    """
    
    MODEL_NAME = "qwen_vl"
    HF_MODEL_ID = "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit"
    SUPPORTED_TASKS = ["query", "caption", "ocr", "grounding", "reasoning"]
    VRAM_REQUIREMENT_GB = 2.0  # With 4-bit
    
    MODEL_VARIANTS = {
        "default": "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit",
        "qwen2.5": "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit",
        "thinking": "unsloth/Qwen3-VL-4B-Thinking-unsloth-bnb-4bit",
        "qwen3": "unsloth/Qwen3-VL-4B-Thinking-unsloth-bnb-4bit",
    }
    
    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        use_4bit: bool = True,
        max_memory: Optional[Dict[str, str]] = None,
        model_id: Optional[str] = None,
        model_variant: str = "default",
    ):
        super().__init__(device, dtype, use_4bit, max_memory)
        
        # Resolve model variant
        if model_id:
            self.model_id = model_id
        else:
            self.model_id = self.MODEL_VARIANTS.get(
                model_variant, 
                self.MODEL_VARIANTS["default"]
            )
        
        self.is_thinking = "thinking" in self.model_id.lower()
    
    def load(self) -> None:
        """Load Qwen VL model"""
        if self._loaded:
            return
        
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        
        logger.info(f"Loading QwenVL from {self.model_id}")
        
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
        
        # Load model (already 4-bit if using unsloth variant)
        if "bnb-4bit" in self.model_id:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_id,
                device_map=self.device if self.device != "cpu" else None,
                trust_remote_code=True,
            )
        else:
            from transformers import BitsAndBytesConfig
            
            if self.use_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self.model_id,
                    quantization_config=quantization_config,
                    device_map=self.device if self.device != "cpu" else None,
                    trust_remote_code=True,
                )
            else:
                self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self.model_id,
                    torch_dtype=torch_dtype,
                    device_map=self.device if self.device != "cpu" else None,
                    trust_remote_code=True,
                )
        
        self.model.eval()
        self._loaded = True
        logger.info("QwenVL loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "query",
        **kwargs
    ) -> VLMOutput:
        """
        Run QwenVL inference.
        
        Args:
            image: Input image
            prompt: Text prompt/question
            task: Task type (query, caption, ocr, reasoning)
            
        Returns:
            VLMOutput with results
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        if task == "caption":
            return self.caption(image, **kwargs)
        elif task == "ocr":
            return self.ocr(image, **kwargs)
        elif task == "reasoning":
            return self.query(image, prompt, reasoning=True, **kwargs)
        else:
            return self.query(image, prompt, **kwargs)
    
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
            reasoning: Include chain-of-thought reasoning
            
        Returns:
            VLMOutput with answer (and reasoning if enabled)
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        # Build conversation
        if reasoning and self.is_thinking:
            prompt = f"Think step by step to answer: {question}"
        else:
            prompt = question
        
        # Use Qwen's chat format
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        # Generate response
        result = self._generate(messages)
        
        # Parse reasoning if present
        answer = result
        reasoning_text = ""
        
        if reasoning and ("<think>" in result or "Let me think" in result):
            # Extract thinking from response
            if "<think>" in result and "</think>" in result:
                import re
                think_match = re.search(r'<think>(.*?)</think>', result, re.DOTALL)
                if think_match:
                    reasoning_text = think_match.group(1).strip()
                    answer = result.split("</think>")[-1].strip()
        
        return VLMOutput(
            answer=answer,
            text=answer,
            reasoning=reasoning_text,
            model_name=self.MODEL_NAME,
            task="query",
            raw_output=result
        )
    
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
        
        prompts = {
            "short": "Describe this image briefly in one sentence.",
            "normal": "Describe this image.",
            "long": "Provide a detailed description of this image, including all visible elements, colors, and composition."
        }
        prompt = prompts.get(length, prompts["normal"])
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        result = self._generate(messages)
        
        return VLMOutput(
            caption=result,
            text=result,
            model_name=self.MODEL_NAME,
            task="caption",
        )
    
    def ocr(
        self,
        image: Union[Image.Image, np.ndarray, str],
        detect_layout: bool = True,
    ) -> VLMOutput:
        """
        Extract text from image.
        
        Args:
            image: Input image
            detect_layout: Preserve layout structure
            
        Returns:
            VLMOutput with text
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        if detect_layout:
            prompt = "Extract all text from this image, preserving the document structure and layout."
        else:
            prompt = "Read and transcribe all text visible in this image."
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        result = self._generate(messages, max_tokens=2048)
        
        from ..base import OCRResult
        
        return VLMOutput(
            text=result,
            ocr_results=[OCRResult(text=result)],
            model_name=self.MODEL_NAME,
            task="ocr",
        )
    
    def _generate(
        self, 
        messages: List[Dict], 
        max_tokens: int = 512
    ) -> str:
        """Generate response from messages"""
        import torch
        
        # Prepare inputs using processor
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Extract image from messages
        image = None
        for msg in messages:
            for content in msg.get("content", []):
                if isinstance(content, dict) and content.get("type") == "image":
                    image = content.get("image")
                    break
        
        inputs = self.processor(
            text=text,
            images=[image] if image else None,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        
        # Decode only new tokens
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        result = self.processor.decode(generated_ids, skip_special_tokens=True)
        
        return result.strip()
