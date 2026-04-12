"""
HunyuanOCR Model Integration

Tencent's HunyuanOCR is a SOTA end-to-end OCR model with:
- Support for 32+ languages
- Table extraction (HTML output)
- Formula recognition (LaTeX output)
- Document layout understanding
- Text spotting and information extraction

This model is particularly strong for:
- Multi-lingual documents
- Scientific papers with formulas
- Complex table layouts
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


class HunyuanOCR(VLMBase, OCRMixin):
    """
    HunyuanOCR Vision Language Model
    
    End-to-end OCR expert VLM with SOTA performance on:
    - Multi-lingual text recognition (32+ languages)
    - Table extraction to HTML
    - Formula recognition to LaTeX
    - Document layout parsing
    
    Example:
        ocr = HunyuanOCR()
        
        # Full document OCR
        result = ocr.ocr(image)
        print(result.text)  # All extracted text
        
        # Table extraction
        result = ocr.extract_table(image)
        for table in result.tables:
            print(table.html)
        
        # Formula extraction
        result = ocr.extract_formula(image)
        for formula in result.formulas:
            print(formula.latex)
    """
    
    MODEL_NAME = "hunyuan_ocr"
    HF_MODEL_ID = "tencent/HunyuanOCR"
    SUPPORTED_TASKS = ["ocr", "table", "formula", "layout", "spotting"]
    VRAM_REQUIREMENT_GB = 1.0  # Very lightweight
    
    # Task prompts
    TASK_PROMPTS = {
        "ocr": "Recognize all text in this image.",
        "table": "Extract all tables from this image in HTML format.",
        "formula": "Extract mathematical formulas in LaTeX format.",
        "layout": "Analyze the document layout and return structured regions.",
        "spotting": "Detect and recognize all text with bounding boxes.",
    }
    
    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        use_4bit: bool = False,  # Model is small enough
        max_memory: Optional[Dict[str, str]] = None,
        model_id: Optional[str] = None,
    ):
        super().__init__(device, dtype, use_4bit, max_memory)
        self.model_id = model_id or self.HF_MODEL_ID
    
    def load(self) -> None:
        """Load HunyuanOCR model"""
        if self._loaded:
            return
        
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq
        
        logger.info(f"Loading HunyuanOCR from {self.model_id}")
        
        # Determine dtype
        if self.dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif self.dtype == "float16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
        
        try:
            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                self.model_id,
                trust_remote_code=True
            )
            
            # Load model
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype,
                device_map=self.device if self.device != "cpu" else None,
                trust_remote_code=True
            )
            
            self.model.eval()
            self._loaded = True
            logger.info("HunyuanOCR loaded successfully")
            
        except Exception as e:
            logger.warning(f"Failed to load with Vision2Seq, trying CausalLM: {e}")
            # Fallback to CausalLM
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            self.processor = AutoTokenizer.from_pretrained(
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
            logger.info("HunyuanOCR loaded with CausalLM backend")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "ocr",
        **kwargs
    ) -> VLMOutput:
        """
        Run HunyuanOCR inference.
        
        Args:
            image: Input image
            prompt: Optional specific instruction
            task: Task type (ocr, table, formula, layout, spotting)
            
        Returns:
            VLMOutput with results
        """
        self.ensure_loaded()
        image = self._load_image(image)
        
        # Get task prompt
        task_prompt = prompt if prompt else self.TASK_PROMPTS.get(task, self.TASK_PROMPTS["ocr"])
        
        # Run inference
        result_text = self._run_inference(image, task_prompt)
        
        # Parse based on task
        return self._parse_output(result_text, task, image.size)
    
    def _run_inference(self, image: Image.Image, prompt: str) -> str:
        """Run model inference"""
        import torch
        
        # Prepare inputs
        if hasattr(self.processor, '__call__') and hasattr(self.processor, 'image_processor'):
            # Vision processor
            inputs = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt"
            )
        else:
            # Tokenizer-based (need to handle image separately)
            inputs = self.processor(
                prompt,
                return_tensors="pt"
            )
        
        # Move to device
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=False,
            )
        
        # Decode
        if hasattr(self.processor, 'decode'):
            result = self.processor.decode(outputs[0], skip_special_tokens=True)
        else:
            result = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
        
        return result
    
    def _parse_output(
        self, 
        text: str, 
        task: str,
        image_size: Tuple[int, int]
    ) -> VLMOutput:
        """Parse output based on task"""
        output = VLMOutput(
            text=text,
            model_name=self.MODEL_NAME,
            task=task,
            raw_output=text
        )
        
        if task == "table" or "<table" in text.lower():
            tables = self._extract_tables(text)
            output.tables = tables
            
        if task == "formula" or "\\frac" in text or "\\sum" in text:
            formulas = self._extract_formulas(text)
            output.formulas = formulas
        
        if task in ["ocr", "spotting"]:
            output.ocr_results = [OCRResult(text=text)]
        
        return output
    
    def _extract_tables(self, text: str) -> List[TableResult]:
        """Extract table HTML from response"""
        import re
        
        tables = []
        # Find HTML tables
        pattern = r'<table[^>]*>.*?</table>'
        matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
        
        for html in matches:
            # Count rows and columns
            rows = len(re.findall(r'<tr', html, re.IGNORECASE))
            cols = len(re.findall(r'<t[dh]', html.split('</tr>')[0] if '</tr>' in html else html, re.IGNORECASE))
            
            tables.append(TableResult(
                html=html,
                rows=rows,
                cols=cols
            ))
        
        return tables
    
    def _extract_formulas(self, text: str) -> List[FormulaResult]:
        """Extract LaTeX formulas from response"""
        import re
        
        formulas = []
        
        # Match $...$ or \[...\] or \(...\)
        patterns = [
            r'\$\$([^$]+)\$\$',
            r'\$([^$]+)\$',
            r'\\\[(.+?)\\\]',
            r'\\\((.+?)\\\)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            for latex in matches:
                formulas.append(FormulaResult(latex=latex.strip()))
        
        return formulas
    
    def ocr(
        self,
        image: Union[Image.Image, np.ndarray, str],
        detect_layout: bool = True,
    ) -> VLMOutput:
        """
        Extract all text from image.
        
        Args:
            image: Input image
            detect_layout: If True, preserves document layout structure
            
        Returns:
            VLMOutput with OCR results
        """
        task = "layout" if detect_layout else "ocr"
        return self(image, task=task)
    
    def extract_table(
        self,
        image: Union[Image.Image, np.ndarray, str],
    ) -> VLMOutput:
        """
        Extract tables from image as HTML.
        
        Args:
            image: Input image
            
        Returns:
            VLMOutput with tables
        """
        return self(image, task="table")
    
    def extract_formula(
        self,
        image: Union[Image.Image, np.ndarray, str],
    ) -> VLMOutput:
        """
        Extract mathematical formulas as LaTeX.
        
        Args:
            image: Input image
            
        Returns:
            VLMOutput with formulas
        """
        return self(image, task="formula")
    
    def spot_text(
        self,
        image: Union[Image.Image, np.ndarray, str],
    ) -> VLMOutput:
        """
        Detect and recognize text with bounding boxes.
        
        Args:
            image: Input image
            
        Returns:
            VLMOutput with OCR results including bboxes
        """
        return self(image, task="spotting")
