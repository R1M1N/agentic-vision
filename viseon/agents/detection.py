"""
Detection Agents

Agents for object detection tasks:
- YOLODetectionAgent: Fast YOLO-based detection
- Florence2DetectionAgent: Zero-shot detection via Florence-2
- Moondream3DetectionAgent: VLM-based detection
- BoundingBoxSelectAgent: Select/filter by class
"""

import gc
import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from . import Agent, AgentType, Detection

logger = logging.getLogger(__name__)


class YOLODetectionAgent(Agent):
    """
    YOLO-based object detection.
    
    Uses Ultralytics YOLO models for fast detection.
    
    Example:
        agent = YOLODetectionAgent(model_path="yolov8n.pt")
        detections = agent(image, Detection.empty())
    """
    
    agent_type = AgentType.DETECTION
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.25,
        classes: Optional[List[int]] = None,
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or f"YOLO({model_path})", auto_unload=auto_unload)
        self.model_path = model_path
        self.confidence = confidence
        self.classes = classes
    
    def load_model(self):
        if self._loaded:
            return
        from ultralytics import YOLO
        self._model = YOLO(self.model_path)
        self._loaded = True
        logger.debug(f"Loaded YOLO model: {self.model_path}")
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        results = self._model(
            image,
            conf=self.confidence,
            classes=self.classes,
            verbose=False,
        )[0]
        
        boxes = results.boxes
        if len(boxes) == 0:
            return Detection.empty()
        
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        
        # Get labels
        labels = [self._model.names[int(c)] for c in cls]
        
        return Detection(
            xyxy=xyxy,
            confidence=conf,
            class_id=cls,
            labels=labels,
        )


class Florence2DetectionAgent(Agent):
    """
    Zero-shot detection using Florence-2.
    
    Detects objects based on text prompt.
    
    Example:
        agent = Florence2DetectionAgent(classes=["person", "car", "dog"])
        detections = agent(image, Detection.empty())
    """
    
    agent_type = AgentType.DETECTION
    
    def __init__(
        self,
        classes: List[str],
        confidence: float = 0.3,
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "Florence2Detect", auto_unload=auto_unload)
        self.classes = classes
        self.confidence = confidence
        self.prompt = ", ".join(classes)
    
    def load_model(self):
        if self._loaded:
            return
        from ..vlm.models.florence2 import Florence2
        self._model = Florence2()
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        result = self._model.detect(image, self.prompt)
        
        if len(result.boxes) == 0:
            return Detection.empty()
        
        w, h = image.size
        xyxy = np.array([
            [b.x_min * w, b.y_min * h, b.x_max * w, b.y_max * h]
            for b in result.boxes
        ])
        conf = np.array([b.confidence for b in result.boxes])
        labels = [b.label for b in result.boxes]
        
        # Map labels to class IDs
        class_map = {c: i for i, c in enumerate(self.classes)}
        class_ids = np.array([class_map.get(l, 0) for l in labels])
        
        return Detection(
            xyxy=xyxy,
            confidence=conf,
            class_id=class_ids,
            labels=labels,
        )


class Moondream3DetectionAgent(Agent):
    """
    VLM-based detection using Moondream3.
    
    Example:
        agent = Moondream3DetectionAgent(target="person")
        detections = agent(image, Detection.empty())
    """
    
    agent_type = AgentType.DETECTION
    
    def __init__(
        self,
        target: str,
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or f"Moondream3({target})", auto_unload=auto_unload)
        self.target = target
    
    def load_model(self):
        if self._loaded:
            return
        from ..vlm.models.moondream3 import Moondream3
        self._model = Moondream3()
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        result = self._model.detect(image, self.target)
        
        if len(result.boxes) == 0:
            return Detection.empty()
        
        w, h = image.size
        xyxy = np.array([
            [b.x_min * w, b.y_min * h, b.x_max * w, b.y_max * h]
            for b in result.boxes
        ])
        conf = np.array([b.confidence for b in result.boxes])
        
        return Detection(
            xyxy=xyxy,
            confidence=conf,
            class_id=np.zeros(len(xyxy), dtype=int),
            labels=[self.target] * len(xyxy),
        )


class BoundingBoxSelectAgent(Agent):
    """
    Filter detections by class label.
    
    Example:
        agent = BoundingBoxSelectAgent(classes=["person", "head"])
        filtered = agent(image, detections)
    """
    
    agent_type = AgentType.FILTER
    
    def __init__(
        self,
        classes: List[str],
        model: str = "florence2",
        confidence: float = 0.3,
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or f"Select({','.join(classes)})", auto_unload=auto_unload)
        self.classes = classes
        self.model = model
        self.confidence = confidence
    
    def load_model(self):
        if self._loaded:
            return
        if self.model == "florence2":
            from ..vlm.models.florence2 import Florence2
            self._model = Florence2()
        elif self.model == "moondream3":
            from ..vlm.models.moondream3 import Moondream3
            self._model = Moondream3()
        else:
            raise ValueError(f"Unknown model: {self.model}")
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        # If we have existing detections, filter by class
        if len(detections) > 0 and detections.labels:
            mask = [l in self.classes for l in detections.labels]
            if any(mask):
                indices = [i for i, m in enumerate(mask) if m]
                return detections[indices]
            return Detection.empty()
        
        # Otherwise, detect new objects
        self.load_model()
        prompt = ", ".join(self.classes)
        
        if hasattr(self._model, 'detect'):
            result = self._model.detect(image, prompt)
        else:
            result = self._model(image, prompt, task="detect")
        
        if len(result.boxes) == 0:
            return Detection.empty()
        
        w, h = image.size
        xyxy = np.array([
            [b.x_min * w, b.y_min * h, b.x_max * w, b.y_max * h]
            for b in result.boxes
        ])
        conf = np.array([b.confidence for b in result.boxes])
        labels = [b.label for b in result.boxes]
        
        return Detection(
            xyxy=xyxy,
            confidence=conf,
            class_id=np.zeros(len(xyxy), dtype=int),
            labels=labels,
        )
