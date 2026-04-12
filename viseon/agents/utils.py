"""
Utility Agents

Agents for workflow control and data manipulation:
- SplitAgent: Split detections for parallel processing
- JoinAgent: Merge results back together
- NMSAgent: Non-Maximum Suppression
- FilterAgent: Filter by confidence/size
- ClassifyAgent: Classify detected regions
- MapAgent: Apply function to each detection
"""

import gc
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from . import Agent, AgentType, Detection

logger = logging.getLogger(__name__)


class SplitAgent(Agent):
    """
    Split detections for processing each independently.
    
    Stores detections in data for later joining.
    """
    
    agent_type = AgentType.SPLIT
    
    def __init__(self, name: Optional[str] = None):
        super().__init__(name=name or "Split", auto_unload=False)
        self._stored_detections: List[Detection] = []
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        # Store each detection separately
        self._stored_detections = []
        for i in range(len(detections)):
            self._stored_detections.append(detections[i])
        
        # Return with split flag
        new_data = dict(detections.data)
        new_data["_split"] = True
        new_data["_split_count"] = len(detections)
        
        return Detection(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            labels=detections.labels,
            data=new_data,
        )


class JoinAgent(Agent):
    """
    Join split detections back together.
    
    Aggregates data from parallel processing.
    """
    
    agent_type = AgentType.JOIN
    
    def __init__(self, name: Optional[str] = None):
        super().__init__(name=name or "Join", auto_unload=False)
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        # Remove split flag
        new_data = {k: v for k, v in detections.data.items() 
                    if not k.startswith("_split")}
        
        return Detection(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            labels=detections.labels,
            data=new_data,
        )


class NMSAgent(Agent):
    """
    Apply Non-Maximum Suppression to remove overlapping detections.
    
    Example:
        agent = NMSAgent(iou_threshold=0.5)
        filtered = agent(image, detections)
    """
    
    agent_type = AgentType.NMS
    
    def __init__(
        self,
        iou_threshold: float = 0.5,
        class_agnostic: bool = False,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or f"NMS(iou={iou_threshold})", auto_unload=False)
        self.iou_threshold = iou_threshold
        self.class_agnostic = class_agnostic
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        if len(detections) <= 1:
            return detections
        
        boxes = detections.xyxy
        scores = detections.confidence
        labels = detections.class_id
        
        if self.class_agnostic:
            keep_indices = self._nms(boxes, scores, self.iou_threshold)
        else:
            # NMS per class
            keep_indices = []
            for cls in np.unique(labels):
                cls_mask = labels == cls
                cls_indices = np.where(cls_mask)[0]
                cls_boxes = boxes[cls_mask]
                cls_scores = scores[cls_mask]
                keep = self._nms(cls_boxes, cls_scores, self.iou_threshold)
                keep_indices.extend(cls_indices[keep].tolist())
        
        return detections[keep_indices]
    
    def _nms(self, boxes: np.ndarray, scores: np.ndarray, threshold: float) -> List[int]:
        """Simple NMS implementation"""
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        
        order = scores.argsort()[::-1]
        keep = []
        
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            
            if len(order) == 1:
                break
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]
        
        return keep


class FilterAgent(Agent):
    """
    Filter detections by various criteria.
    
    Example:
        agent = FilterAgent(min_confidence=0.5, min_area=100)
        filtered = agent(image, detections)
    """
    
    agent_type = AgentType.FILTER
    
    def __init__(
        self,
        min_confidence: Optional[float] = None,
        max_confidence: Optional[float] = None,
        min_area: Optional[float] = None,
        max_area: Optional[float] = None,
        classes: Optional[List[str]] = None,
        exclude_classes: Optional[List[str]] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "Filter", auto_unload=False)
        self.min_confidence = min_confidence
        self.max_confidence = max_confidence
        self.min_area = min_area
        self.max_area = max_area
        self.classes = set(classes) if classes else None
        self.exclude_classes = set(exclude_classes) if exclude_classes else None
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        if len(detections) == 0:
            return detections
        
        mask = np.ones(len(detections), dtype=bool)
        
        # Confidence filter
        if self.min_confidence is not None:
            mask &= detections.confidence >= self.min_confidence
        if self.max_confidence is not None:
            mask &= detections.confidence <= self.max_confidence
        
        # Area filter
        if self.min_area is not None or self.max_area is not None:
            areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * \
                    (detections.xyxy[:, 3] - detections.xyxy[:, 1])
            if self.min_area is not None:
                mask &= areas >= self.min_area
            if self.max_area is not None:
                mask &= areas <= self.max_area
        
        # Class filter
        if self.classes and detections.labels:
            mask &= np.array([l in self.classes for l in detections.labels])
        if self.exclude_classes and detections.labels:
            mask &= np.array([l not in self.exclude_classes for l in detections.labels])
        
        indices = np.where(mask)[0]
        return detections[indices.tolist()]


class ClassifyAgent(Agent):
    """
    Classify detected regions into categories.
    
    Example:
        agent = ClassifyAgent(categories=["cat", "dog", "bird"])
        result = agent(image, detections)
        # Updates labels based on classification
    """
    
    agent_type = AgentType.CLASSIFICATION
    
    def __init__(
        self,
        categories: List[str],
        model: str = "clip",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "Classify", auto_unload=auto_unload)
        self.categories = categories
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "clip":
            from ..vlm.models.clip import CLIP
            self._model = CLIP()
        elif self.model_name == "moondream3":
            from ..vlm.models.moondream3 import Moondream3
            self._model = Moondream3()
        else:
            from ..vlm.models.clip import CLIP
            self._model = CLIP()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        if len(detections) == 0:
            return detections
        
        self.load_model()
        
        new_labels = []
        new_confidences = []
        
        for i in range(len(detections)):
            box = detections.xyxy[i]
            x1, y1, x2, y2 = map(int, box)
            crop = image.crop((x1, y1, x2, y2))
            
            if hasattr(self._model, 'classify'):
                result = self._model.classify(crop, self.categories)
                new_labels.append(result.answer)
                prob = result.raw_output.get(result.answer, 1.0) if result.raw_output else 1.0
                new_confidences.append(prob)
            else:
                # Fallback to VQA
                question = f"Is this a {' or '.join(self.categories)}?"
                result = self._model.query(crop, question)
                new_labels.append(result.answer)
                new_confidences.append(1.0)
        
        return Detection(
            xyxy=detections.xyxy,
            confidence=np.array(new_confidences),
            class_id=np.arange(len(detections)),
            labels=new_labels,
            data=detections.data,
        )


class MapAgent(Agent):
    """
    Apply a custom function to each detection.
    
    Example:
        def add_area(det, image):
            w = det.xyxy[0, 2] - det.xyxy[0, 0]
            h = det.xyxy[0, 3] - det.xyxy[0, 1]
            det.data["area"] = w * h
            return det
        
        agent = MapAgent(fn=add_area)
        result = agent(image, detections)
    """
    
    agent_type = AgentType.TRANSFORM
    
    def __init__(
        self,
        fn: Callable[[Detection, Image.Image], Detection],
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "Map", auto_unload=False)
        self.fn = fn
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        if len(detections) == 0:
            return detections
        
        results = []
        for i in range(len(detections)):
            single = detections[i]
            result = self.fn(single, image)
            results.append(result)
        
        # Merge results
        if not results:
            return Detection.empty()
        
        xyxy = np.vstack([r.xyxy for r in results])
        confidence = np.concatenate([r.confidence for r in results])
        class_id = np.concatenate([r.class_id for r in results])
        labels = []
        for r in results:
            if r.labels:
                labels.extend(r.labels)
        
        # Merge data
        merged_data = {}
        for key in results[0].data.keys():
            merged_data[key] = [r.data.get(key) for r in results]
        
        return Detection(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
            labels=labels if labels else None,
            data=merged_data,
        )


class CropAgent(Agent):
    """
    Crop detected regions from image.
    
    Stores cropped images in detection data.
    
    Example:
        agent = CropAgent()
        result = agent(image, detections)
        for crop in result.data["crops"]:
            crop.show()
    """
    
    agent_type = AgentType.TRANSFORM
    
    def __init__(
        self,
        padding: int = 0,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "Crop", auto_unload=False)
        self.padding = padding
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        if len(detections) == 0:
            return detections
        
        crops = []
        for i in range(len(detections)):
            box = detections.xyxy[i]
            x1 = max(0, int(box[0]) - self.padding)
            y1 = max(0, int(box[1]) - self.padding)
            x2 = min(image.width, int(box[2]) + self.padding)
            y2 = min(image.height, int(box[3]) + self.padding)
            
            crop = image.crop((x1, y1, x2, y2))
            crops.append(crop)
        
        new_data = dict(detections.data)
        new_data["crops"] = crops
        
        return Detection(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            labels=detections.labels,
            data=new_data,
        )
