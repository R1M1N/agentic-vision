"""
GLM-4V Model Integration

Zhipu AI's GLM-4.6V-Flash for:
- Native function calling
- Multimodal generation
- Document understanding
- Interleaved image-text generation
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import VLMBase, VLMOutput, VQAMixin

logger = logging.getLogger(__name__)


class GLM4V(VLMBase, VQAMixin):
    """
    GLM-4V Multimodal Model
    
    Features:
    - Native function calling
    - Document understanding
    - Multimodal reasoning
    - Tool use capabilities
    
    Example:
        glm = GLM4V()
        
        # Query with function calling
        result = glm.query_with_tools(image, "What's the weather?", tools=[...])
    """
    
    MODEL_NAME = "glm_4v"
    HF_MODEL_ID = "zai-org/GLM-4.6V-Flash"
    SUPPORTED_TASKS = ["query", "function_calling", "generation", "document"]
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
        
        logger.info(f"Loading GLM-4V from {self.model_id}")
        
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
        logger.info("GLM-4V loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "query",
        **kwargs
    ) -> VLMOutput:
        self.ensure_loaded()
        
        if task == "function_calling":
            return self.query_with_tools(image, prompt, **kwargs)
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
        
        result = self._run_inference(image, question)
        
        return VLMOutput(
            answer=result,
            text=result,
            model_name=self.MODEL_NAME,
            task="query",
        )
    
    def query_with_tools(
        self,
        image: Union[Image.Image, np.ndarray, str],
        question: str,
        tools: Optional[List[Dict]] = None,
    ) -> VLMOutput:
        """Query with function calling capability"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        # Format tools into prompt
        if tools:
            tool_desc = "\n".join([
                f"- {t['name']}: {t.get('description', '')}"
                for t in tools
            ])
            prompt = f"Available tools:\n{tool_desc}\n\nQuestion: {question}\n\nIf a tool is needed, respond with: CALL: tool_name(args)"
        else:
            prompt = question
        
        result = self._run_inference(image, prompt)
        
        # Parse tool calls
        tool_calls = self._parse_tool_calls(result)
        
        return VLMOutput(
            answer=result,
            text=result,
            tool_calls=tool_calls,
            model_name=self.MODEL_NAME,
            task="function_calling",
        )
    
    def _run_inference(self, image: Image.Image, prompt: str) -> str:
        import torch
        
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
        
        return self.processor.decode(outputs[0], skip_special_tokens=True)
    
    def _parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Parse tool calls from response"""
        import re
        
        tool_calls = []
        pattern = r'CALL:\s*(\w+)\((.*?)\)'
        
        for match in re.finditer(pattern, text):
            tool_calls.append({
                "name": match.group(1),
                "arguments": match.group(2),
            })
        
        return tool_calls
