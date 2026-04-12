"""
dots.ocr Model Integration

RedNote's dots.ocr is a multilingual document layout parser with:
- SOTA OCR accuracy
- Table detection and extraction
- Formula recognition
- Layout analysis with region detection
- Support for multiple languages
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import (
    VLMBase,
    VLMOutput,
    BoundingBox,
    OCRResult,
    TableResult,
    FormulaResult,
    OCRMixin,
)

logger = logging.getLogger(__name__)


class DotsOCR(VLMBase, OCRMixin):
    """
    dots.ocr Document Layout Parser
    
    Multilingual OCR with:
    - Document layout analysis
    - Table detection and HTML extraction
    - Formula detection and LaTeX conversion
    - Text detection with bounding boxes
    
    Example:
        ocr = DotsOCR()
        
        # Full document OCR
        result = ocr.ocr(document_image)
        print(result.text)
        
        # Layout analysis
        result = ocr.analyze_layout(image)
        for box in result.boxes:
            print(f"{box.label}: {box.to_xyxy(w, h)}")
    """
    
    MODEL_NAME = "dots_ocr"
    HF_MODEL_ID = "rednote-hilab/dots.ocr"
    SUPPORTED_TASKS = ["ocr", "layout", "table", "formula", "detection"]
    VRAM_REQUIREMENT_GB = 1.5
    
    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        use_4bit: bool = False,
        max_memory: Optional[Dict[str, str]] = None,
        model_id: Optional[str] = None,
    ):
        super().__init__(device, dtype, use_4bit, max_memory)
        self.model_id = model_id or self.HF_MODEL_ID
    
    def load(self) -> None:
        """Load dots.ocr model"""
        if self._loaded:
            return
        
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM
        
        logger.info(f"Loading dots.ocr from {self.model_id}")
        
        torch_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float16
        
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch_dtype,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True
        )
        
        self.model.eval()
        self._loaded = True
        logger.info("dots.ocr loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "ocr",
        **kwargs
    ) -> VLMOutput:
        self.ensure_loaded()
        image = self._load_image(image)
        
        if task == "layout":
            return self.analyze_layout(image)
        elif task == "table":
            return self.extract_table(image)
        elif task == "formula":
            return self.extract_formula(image)
        else:
            return self.ocr(image, **kwargs)
    
    def ocr(
        self,
        image: Union[Image.Image, np.ndarray, str],
        detect_layout: bool = True,
    ) -> VLMOutput:
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = "Extract all text from this document with layout structure." if detect_layout else "Read all text in this image."
        result = self._run_inference(image, prompt)
        
        return VLMOutput(
            text=result,
            ocr_results=[OCRResult(text=result)],
            model_name=self.MODEL_NAME,
            task="ocr",
        )
    
    def analyze_layout(self, image: Union[Image.Image, np.ndarray, str]) -> VLMOutput:
        """Analyze document layout and detect regions"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = "Analyze the document layout. Identify text blocks, tables, figures, and formulas."
        result = self._run_inference(image, prompt)
        
        return VLMOutput(
            text=result,
            model_name=self.MODEL_NAME,
            task="layout",
        )
    
    def extract_table(self, image: Union[Image.Image, np.ndarray, str]) -> VLMOutput:
        """Extract tables as HTML"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = "Extract all tables from this document as HTML."
        result = self._run_inference(image, prompt)
        
        tables = self._parse_tables(result)
        
        return VLMOutput(
            text=result,
            tables=tables,
            model_name=self.MODEL_NAME,
            task="table",
        )
    
    def extract_formula(self, image: Union[Image.Image, np.ndarray, str]) -> VLMOutput:
        """Extract formulas as LaTeX"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        prompt = "Extract all mathematical formulas as LaTeX."
        result = self._run_inference(image, prompt)
        
        formulas = self._parse_formulas(result)
        
        return VLMOutput(
            text=result,
            formulas=formulas,
            model_name=self.MODEL_NAME,
            task="formula",
        )
    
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
        pattern = r'<table[^>]*>.*?</table>'
        for html in re.findall(pattern, text, re.DOTALL | re.IGNORECASE):
            tables.append(TableResult(html=html))
        return tables
    
    def _parse_formulas(self, text: str) -> List[FormulaResult]:
        import re
        formulas = []
        for pattern in [r'\$\$([^$]+)\$\$', r'\$([^$]+)\$', r'\\\[(.+?)\\\]']:
            for latex in re.findall(pattern, text, re.DOTALL):
                formulas.append(FormulaResult(latex=latex.strip()))
        return formulas
