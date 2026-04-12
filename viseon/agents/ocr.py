"""
OCR Agents

Agents for text extraction:
- OCRAgent: General OCR using HunyuanOCR
- TableOCRAgent: Extract tables from images
- DocumentOCRAgent: Full document parsing with layout
"""

import gc
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from . import Agent, AgentType, Detection

logger = logging.getLogger(__name__)


class OCRAgent(Agent):
    """
    Extract text from image/regions using OCR.
    
    If detections are provided, crops each region and runs OCR.
    Otherwise, runs OCR on full image.
    
    Example:
        agent = OCRAgent()
        result = agent(document_image, Detection.empty())
        print(result.data["text"])
    """
    
    agent_type = AgentType.OCR
    
    def __init__(
        self,
        model: str = "hunyuan_ocr",
        preserve_layout: bool = True,
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or f"OCR({model})", auto_unload=auto_unload)
        self.model_name = model
        self.preserve_layout = preserve_layout
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "hunyuan_ocr":
            from ..vlm.models.hunyuan_ocr import HunyuanOCR
            self._model = HunyuanOCR()
        elif self.model_name == "dots_ocr":
            from ..vlm.models.dots_ocr import DotsOCR
            self._model = DotsOCR()
        elif self.model_name == "qwen_vl":
            from ..vlm.models.qwen_vl import QwenVL
            self._model = QwenVL()
        else:
            raise ValueError(f"Unknown OCR model: {self.model_name}")
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if len(detections) == 0:
            # OCR on full image
            result = self._model.ocr(image, detect_layout=self.preserve_layout)
            
            return Detection(
                xyxy=np.array([[0, 0, image.width, image.height]]),
                confidence=np.array([1.0]),
                class_id=np.array([0]),
                labels=["text"],
                data={"text": [result.text], "full_text": result.text},
            )
        
        # OCR on each detection region
        texts = []
        for i in range(len(detections)):
            box = detections.xyxy[i]
            x1, y1, x2, y2 = map(int, box)
            crop = image.crop((x1, y1, x2, y2))
            
            result = self._model.ocr(crop, detect_layout=False)
            texts.append(result.text)
        
        # Add text to detection data
        new_data = dict(detections.data)
        new_data["text"] = texts
        
        return Detection(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            labels=detections.labels,
            data=new_data,
        )


class TableOCRAgent(Agent):
    """
    Extract tables from document images as HTML.
    
    Example:
        agent = TableOCRAgent()
        result = agent(spreadsheet_image, Detection.empty())
        for table_html in result.data["tables"]:
            print(table_html)
    """
    
    agent_type = AgentType.OCR
    
    def __init__(
        self,
        model: str = "hunyuan_ocr",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "TableOCR", auto_unload=auto_unload)
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "hunyuan_ocr":
            from ..vlm.models.hunyuan_ocr import HunyuanOCR
            self._model = HunyuanOCR()
        elif self.model_name == "dolphin_v2":
            from ..vlm.models.dolphin_v2 import DolphinV2
            self._model = DolphinV2()
        else:
            from ..vlm.models.dots_ocr import DotsOCR
            self._model = DotsOCR()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if hasattr(self._model, 'extract_table'):
            result = self._model.extract_table(image)
        else:
            result = self._model(image, task="table")
        
        tables = [t.html for t in result.tables] if result.tables else []
        
        return Detection(
            xyxy=np.array([[0, 0, image.width, image.height]]),
            confidence=np.array([1.0]),
            class_id=np.array([0]),
            labels=["table"],
            data={"tables": tables, "table_count": len(tables)},
        )


class FormulaOCRAgent(Agent):
    """
    Extract mathematical formulas as LaTeX.
    
    Example:
        agent = FormulaOCRAgent()
        result = agent(equation_image, Detection.empty())
        print(result.data["formulas"])  # LaTeX strings
    """
    
    agent_type = AgentType.OCR
    
    def __init__(
        self,
        model: str = "hunyuan_ocr",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "FormulaOCR", auto_unload=auto_unload)
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "hunyuan_ocr":
            from ..vlm.models.hunyuan_ocr import HunyuanOCR
            self._model = HunyuanOCR()
        else:
            from ..vlm.models.dots_ocr import DotsOCR
            self._model = DotsOCR()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if hasattr(self._model, 'extract_formula'):
            result = self._model.extract_formula(image)
        else:
            result = self._model(image, task="formula")
        
        formulas = [f.latex for f in result.formulas] if result.formulas else []
        
        return Detection(
            xyxy=np.array([[0, 0, image.width, image.height]]),
            confidence=np.array([1.0]),
            class_id=np.array([0]),
            labels=["formula"],
            data={"formulas": formulas, "formula_count": len(formulas)},
        )


class DocumentOCRAgent(Agent):
    """
    Full document parsing with text, tables, and formulas.
    
    Example:
        agent = DocumentOCRAgent()
        result = agent(pdf_page_image, Detection.empty())
        print(result.data["text"])
        print(result.data["tables"])
        print(result.data["formulas"])
    """
    
    agent_type = AgentType.OCR
    
    def __init__(
        self,
        model: str = "dolphin_v2",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "DocumentOCR", auto_unload=auto_unload)
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "dolphin_v2":
            from ..vlm.models.dolphin_v2 import DolphinV2
            self._model = DolphinV2()
        elif self.model_name == "dots_ocr":
            from ..vlm.models.dots_ocr import DotsOCR
            self._model = DotsOCR()
        else:
            from ..vlm.models.hunyuan_ocr import HunyuanOCR
            self._model = HunyuanOCR()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if hasattr(self._model, 'parse_document'):
            result = self._model.parse_document(image)
        else:
            result = self._model.ocr(image, detect_layout=True)
        
        tables = [t.html for t in result.tables] if result.tables else []
        formulas = [f.latex for f in result.formulas] if result.formulas else []
        
        return Detection(
            xyxy=np.array([[0, 0, image.width, image.height]]),
            confidence=np.array([1.0]),
            class_id=np.array([0]),
            labels=["document"],
            data={
                "text": result.text,
                "tables": tables,
                "formulas": formulas,
            },
        )
