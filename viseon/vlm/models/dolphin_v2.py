"""
Dolphin-V2 Model Integration

ByteDance's Dolphin for document parsing:
- Universal document parsing
- Layout analysis
- Table/formula/code extraction
"""

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from ..base import VLMBase, VLMOutput, OCRMixin, TableResult, FormulaResult

logger = logging.getLogger(__name__)


class DolphinV2(VLMBase, OCRMixin):
    """
    Dolphin-V2 Document Parser
    
    Universal document parsing for:
    - Layout analysis
    - Table extraction
    - Formula extraction
    - Code block detection
    
    Example:
        dolphin = DolphinV2()
        result = dolphin.parse_document(pdf_image)
        print(result.tables)
        print(result.formulas)
    """
    
    MODEL_NAME = "dolphin_v2"
    HF_MODEL_ID = "ByteDance/Dolphin-v2"
    SUPPORTED_TASKS = ["ocr", "document", "table", "code", "formula"]
    VRAM_REQUIREMENT_GB = 2.5
    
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
        
        logger.info(f"Loading Dolphin-V2 from {self.model_id}")
        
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
        logger.info("Dolphin-V2 loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "document",
        **kwargs
    ) -> VLMOutput:
        self.ensure_loaded()
        
        if task == "table":
            return self.extract_table(image)
        elif task == "formula":
            return self.extract_formula(image)
        elif task == "code":
            return self.extract_code(image)
        else:
            return self.ocr(image, **kwargs)
    
    def ocr(self, image: Union[Image.Image, np.ndarray, str], detect_layout: bool = True) -> VLMOutput:
        """Full document OCR with layout"""
        self.ensure_loaded()
        image = self._load_image(image)
        result = self._run_inference(image, "Parse this document completely.")
        return VLMOutput(text=result, model_name=self.MODEL_NAME, task="ocr")
    
    def extract_table(self, image: Union[Image.Image, np.ndarray, str]) -> VLMOutput:
        """Extract tables as HTML"""
        self.ensure_loaded()
        image = self._load_image(image)
        result = self._run_inference(image, "Extract all tables as HTML.")
        tables = self._parse_tables(result)
        return VLMOutput(text=result, tables=tables, model_name=self.MODEL_NAME, task="table")
    
    def extract_formula(self, image: Union[Image.Image, np.ndarray, str]) -> VLMOutput:
        """Extract formulas as LaTeX"""
        self.ensure_loaded()
        image = self._load_image(image)
        result = self._run_inference(image, "Extract mathematical formulas as LaTeX.")
        formulas = self._parse_formulas(result)
        return VLMOutput(text=result, formulas=formulas, model_name=self.MODEL_NAME, task="formula")
    
    def extract_code(self, image: Union[Image.Image, np.ndarray, str]) -> VLMOutput:
        """Extract code blocks from document"""
        self.ensure_loaded()
        image = self._load_image(image)
        result = self._run_inference(image, "Extract all code blocks with language detection.")
        return VLMOutput(text=result, model_name=self.MODEL_NAME, task="code")
    
    def parse_document(self, image: Union[Image.Image, np.ndarray, str]) -> VLMOutput:
        """Full document parsing with all elements"""
        self.ensure_loaded()
        image = self._load_image(image)
        result = self._run_inference(image, "Parse this document. Extract text, tables, formulas, and code.")
        tables = self._parse_tables(result)
        formulas = self._parse_formulas(result)
        return VLMOutput(text=result, tables=tables, formulas=formulas, model_name=self.MODEL_NAME, task="document")
    
    def _run_inference(self, image: Image.Image, prompt: str) -> str:
        import torch
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=2048, do_sample=False)
        return self.processor.decode(outputs[0], skip_special_tokens=True)
    
    def _parse_tables(self, text: str) -> List[TableResult]:
        import re
        tables = []
        for html in re.findall(r'<table[^>]*>.*?</table>', text, re.DOTALL | re.IGNORECASE):
            tables.append(TableResult(html=html))
        return tables
    
    def _parse_formulas(self, text: str) -> List[FormulaResult]:
        import re
        formulas = []
        for pattern in [r'\$\$([^$]+)\$\$', r'\$([^$]+)\$', r'\\\[(.+?)\\\]']:
            for latex in re.findall(pattern, text, re.DOTALL):
                formulas.append(FormulaResult(latex=latex.strip()))
        return formulas
