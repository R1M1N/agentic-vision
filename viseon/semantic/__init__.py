"""
Semantic Segmentation Module

Universal and Efficient Segmentation using SOTA datasets (COCO, ADE20K, Cityscapes).
Integrates OneFormer (Universal) and SegFormer (Efficient).
"""

import gc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SegmentationMap:
    """Result of a segmentation operation"""
    mask: np.ndarray  # (H, W), integer class IDs
    labels: Dict[int, str]  # Class ID -> Label Name
    visualized: Optional[Image.Image] = None  # Color-coded overlay
    
    def get_color_mask(self) -> Image.Image:
        """Create RGB mask from label IDs"""
        if self.visualized:
            return self.visualized
            
        # Random colors for visualization if not provided
        h, w = self.mask.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        
        unique_ids = np.unique(self.mask)
        for uid in unique_ids:
            if uid == -1: continue # Ignore
            np.random.seed(uid)
            color = np.random.randint(0, 255, 3)
            color_mask[self.mask == uid] = color
            
        return Image.fromarray(color_mask)

# =============================================================================
# SEMANTIC SEGMENTOR
# =============================================================================

class SemanticSegmentor:
    """
    Universal Segmentation using OneFormer and efficient Semantic Segmentation using SegFormer.
    """
    
    # Model Hub
    MODELS = {
        # Universal (OneFormer) - Best for general purpose (Panoptic = Semantic + Instance)
        "one_former_coco": "shi-labs/oneformer_coco_swin_large", 
        "one_former_ade20k": "shi-labs/oneformer_ade20k_swin_large",
        
        # Efficient (SegFormer) - Best for speed
        "segformer_b0": "nvidia/segformer-b0-finetuned-ade-512-512",
        "segformer_b5": "nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
        
        # High Precision (Mask2Former)
        "mask2former_swin": "facebook/mask2former-swin-large-ade-semantic",
    }
    
    def __init__(self, model_name: str = "one_former_ade20k", task: str = "semantic", device: str = "auto"):
        """
        Args:
            model_name: ID from MODELS or HF Hub
            task: 'semantic', 'instance', or 'panoptic' (Only OneFormer supports all)
        """
        self.model_name = model_name
        self.task = task
        self.device = device
        self._model = None
        self._processor = None
        self._loaded = False
        
    def load(self):
        if self._loaded: return
        
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
        model_id = self.MODELS.get(self.model_name, self.model_name)
        logger.info(f"Loading Segmentation Model: {model_id}")
        
        try:
            # Detect model architecture
            if "oneformer" in model_id:
                from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor
                self._processor = OneFormerProcessor.from_pretrained(model_id)
                self._model = OneFormerForUniversalSegmentation.from_pretrained(model_id).to(self.device)
            elif "segformer" in model_id:
                from transformers import SegFormerForSemanticSegmentation, SegFormerImageProcessor
                self._processor = SegFormerImageProcessor.from_pretrained(model_id)
                self._model = SegFormerForSemanticSegmentation.from_pretrained(model_id).to(self.device)
            elif "mask2former" in model_id:
                from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
                self._processor = Mask2FormerImageProcessor.from_pretrained(model_id)
                self._model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id).to(self.device)
            else:
                # Default fallback to OneFormer logic if unknown but requested (or let transformers auto-class handle it)
                from transformers import AutoModelForSemanticSegmentation, AutoImageProcessor
                self._processor = AutoImageProcessor.from_pretrained(model_id)
                self._model = AutoModelForSemanticSegmentation.from_pretrained(model_id).to(self.device)

            self._model.eval()
            self._loaded = True
            
        except ImportError:
            logger.error("Segmentation requires `transformers` and `torch`.")
            raise

    def segment(self, image: Union[Image.Image, str]) -> SegmentationMap:
        """
        Perform segmentation (semantic, instance, or panoptic).
        """
        self.load()
        
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
            
        # OneFormer Logic
        if "oneformer" in self.model_name.lower():
            inputs = self._processor(images=image, task_inputs=[self.task], return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self._model(**inputs)
            
            # Post-process
            if self.task == "semantic":
                predicted_map = self._processor.post_process_semantic_segmentation(outputs, target_sizes=[image.size[::-1]])[0]
            elif self.task == "panoptic":
                predicted_map = self._processor.post_process_panoptic_segmentation(outputs, target_sizes=[image.size[::-1]])[0]["segmentation"]
            else: # instance
                predicted_map = self._processor.post_process_instance_segmentation(outputs, target_sizes=[image.size[::-1]])[0]["segmentation"]
                
        # SegFormer/Standard Logic (Semantic mainly)
        else:
            inputs = self._processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self._model(**inputs)
            
            logits = outputs.logits
            # Upsample logits to image size
            upsampled_logits = torch.nn.functional.interpolate(
                logits,
                size=image.size[::-1],
                mode="bilinear",
                align_corners=False,
            )
            predicted_map = upsampled_logits.argmax(dim=1)[0]
            
        mask_np = predicted_map.cpu().numpy()
        
        # Get labels
        labels = {}
        unique_ids = np.unique(mask_np)
        
        id2label = self._model.config.id2label
        for uid in unique_ids:
            if uid == -1: continue
            labels[int(uid)] = id2label.get(int(uid), f"Class {uid}")
            
        return SegmentationMap(
            mask=mask_np,
            labels=labels
        )


# =============================================================================
# TOOLS
# =============================================================================

SEMANTIC_TOOLS = [
    {
        "name": "segment_scene_semantic",
        "description": "Segment entire scene into semantic classes (sky, road, person, etc.). Best for scene understanding.",
        "parameters": {
            "type": "object",
            "properties": {
                "model_type": {"type": "string", "enum": ["universal", "efficient"], "description": "Universal (OneFormer) or Efficient (SegFormer)"}
            },
            "required": []
        }
    },
    {
        "name": "segment_scene_panoptic",
        "description": "Segment scene identifying both 'stuff' (grass, sky) and individual 'things' (person 1, person 2).",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]

def get_semantic_tool_definitions() -> List[Dict]:
    return SEMANTIC_TOOLS

# =============================================================================
# WRAPPERS
# =============================================================================

def segment_scene_semantic(image: Any, model_type: str = "universal") -> Dict[str, Any]:
    model_name = "one_former_ade20k" if model_type == "universal" else "segformer_b0"
    seg = SemanticSegmentor(model_name=model_name, task="semantic")
    result = seg.segment(image)
    
    # Return summary
    return {
        "found_classes": list(result.labels.values()),
        "map_shape": result.mask.shape
    }

def segment_scene_panoptic(image: Any) -> Dict[str, Any]:
    seg = SemanticSegmentor(model_name="one_former_ade20k", task="panoptic")
    result = seg.segment(image)
    return {
        "found_segments": list(result.labels.values()),
        "map_shape": result.mask.shape
    }
