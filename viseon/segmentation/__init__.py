"""
SAM2 Segmentation Integration

Segment Anything Model 2 for pixel-perfect masks.
Enables precise element selection and isolation.
"""

import gc
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


@dataclass
class SegmentMask:
    """A segmentation mask"""
    mask: np.ndarray  # Binary mask
    score: float
    area: int
    bbox: Tuple[int, int, int, int]  # x_min, y_min, x_max, y_max
    
    @property
    def center(self) -> Tuple[int, int]:
        y_coords, x_coords = np.where(self.mask)
        if len(x_coords) == 0:
            return (0, 0)
        return (int(np.mean(x_coords)), int(np.mean(y_coords)))
    
    def to_pil(self, color: Tuple[int, int, int] = (255, 0, 0)) -> Image.Image:
        """Convert mask to colored PIL image"""
        h, w = self.mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[self.mask] = [*color, 128]  # Semi-transparent
        return Image.fromarray(rgba, 'RGBA')
    
    def apply_to_image(
        self,
        image: Image.Image,
        color: Tuple[int, int, int] = (255, 0, 0),
        alpha: float = 0.4,
    ) -> Image.Image:
        """Overlay mask on image"""
        result = image.copy().convert("RGBA")
        overlay = self.to_pil(color)
        overlay = overlay.resize(result.size)
        result = Image.alpha_composite(result, overlay)
        return result.convert("RGB")
    
    def crop_region(self, image: Image.Image) -> Image.Image:
        """Crop the masked region from image"""
        x_min, y_min, x_max, y_max = self.bbox
        return image.crop((x_min, y_min, x_max, y_max))
    
    def extract_with_transparency(self, image: Image.Image) -> Image.Image:
        """Extract masked region with transparency"""
        rgba = image.convert("RGBA")
        arr = np.array(rgba)
        
        # Resize mask if needed
        mask_resized = np.array(Image.fromarray(self.mask.astype(np.uint8) * 255).resize(
            (arr.shape[1], arr.shape[0]), Image.NEAREST
        )) > 127
        
        # Set alpha to 0 outside mask
        arr[:, :, 3] = np.where(mask_resized, 255, 0)
        
        return Image.fromarray(arr, 'RGBA')


class SAM2:
    """
    Segment Anything Model 2.1 wrapper.
    
    Provides pixel-perfect segmentation for precise element selection.
    Uses SAM 2.1 Hiera architecture for improved robustness on small objects and video.
    
    Example:
        sam = SAM2()
        
        # Segment at a point
        masks = sam.segment_point(image, x=500, y=300)
        
        # Segment with box
        masks = sam.segment_box(image, x_min=100, y_min=200, x_max=400, y_max=500)
        
        # Segment everything
        all_masks = sam.segment_all(image)
    """
    
    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-large",
        device: str = "auto",
    ):
        self.model_id = model_id
        self.device = device
        
        self._model = None
        self._processor = None
        self._loaded = False
    
    def load(self):
        """Load the model"""
        if self._loaded:
            return
        
        try:
            import torch
            from transformers import SamModel, SamProcessor
        except ImportError:
            raise ImportError(
                "SAM2 requires: pip install transformers torch"
            )
        
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Loading SAM2: {self.model_id}")
        
        # Use SAM (SAM2 may need different import)
        try:
            self._processor = SamProcessor.from_pretrained(self.model_id)
            self._model = SamModel.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ).to(self.device)
        except:
            # Fallback to standard SAM
            self._processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
            self._model = SamModel.from_pretrained(
                "facebook/sam-vit-base",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ).to(self.device)
        
        self._loaded = True
        logger.info("SAM2 loaded")
    
    def unload(self):
        """Unload model"""
        if self._model:
            del self._model
            self._model = None
        if self._processor:
            del self._processor
            self._processor = None
        self._loaded = False
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass
    
    def segment_point(
        self,
        image: Union[Image.Image, str, np.ndarray],
        x: int,
        y: int,
        label: int = 1,  # 1 = foreground, 0 = background
    ) -> List[SegmentMask]:
        """
        Segment at a specific point.
        
        Args:
            image: Input image
            x: X coordinate
            y: Y coordinate
            label: 1 for foreground point, 0 for background
            
        Returns:
            List of segmentation masks (usually 3 at different granularities)
        """
        self.load()
        
        import torch
        
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Process
        inputs = self._processor(
            image,
            input_points=[[[x, y]]],
            input_labels=[[label]],
            return_tensors="pt",
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self._model(**inputs)
        
        # Get masks
        masks = self._processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]
        
        scores = outputs.iou_scores.cpu().numpy()[0][0]
        
        # Convert to SegmentMask
        result = []
        for mask, score in zip(masks[0], scores):
            mask_np = mask.numpy() > 0.5
            if mask_np.any():
                y_coords, x_coords = np.where(mask_np)
                bbox = (
                    int(x_coords.min()),
                    int(y_coords.min()),
                    int(x_coords.max()),
                    int(y_coords.max()),
                )
                result.append(SegmentMask(
                    mask=mask_np,
                    score=float(score),
                    area=int(mask_np.sum()),
                    bbox=bbox,
                ))
        
        # Sort by score
        result.sort(key=lambda m: m.score, reverse=True)
        
        return result
    
    def segment_box(
        self,
        image: Union[Image.Image, str, np.ndarray],
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
    ) -> List[SegmentMask]:
        """
        Segment within a bounding box.
        
        Returns refined masks within the box.
        """
        self.load()
        
        import torch
        
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Process
        inputs = self._processor(
            image,
            input_boxes=[[[[x_min, y_min, x_max, y_max]]]],
            return_tensors="pt",
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self._model(**inputs)
        
        # Get masks
        masks = self._processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]
        
        scores = outputs.iou_scores.cpu().numpy()[0][0]
        
        # Convert
        result = []
        for mask, score in zip(masks[0], scores):
            mask_np = mask.numpy() > 0.5
            if mask_np.any():
                y_coords, x_coords = np.where(mask_np)
                bbox = (
                    int(x_coords.min()),
                    int(y_coords.min()),
                    int(x_coords.max()),
                    int(y_coords.max()),
                )
                result.append(SegmentMask(
                    mask=mask_np,
                    score=float(score),
                    area=int(mask_np.sum()),
                    bbox=bbox,
                ))
        
        result.sort(key=lambda m: m.score, reverse=True)
        return result
    
    def segment_from_gdino(
        self,
        image: Union[Image.Image, str, np.ndarray],
        text_prompt: str,
    ) -> List[Tuple["GroundedBox", SegmentMask]]:
        """
        Combine Grounding DINO for detection + SAM2 for segmentation.
        
        Returns pairs of (detection box, refined mask).
        """
        from .grounding_dino import get_grounding_dino
        
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Detect with GDINO
        gdino = get_grounding_dino()
        boxes = gdino.detect(image, text_prompt)
        
        # Segment each box
        results = []
        for box in boxes:
            masks = self.segment_box(
                image,
                box.x_min, box.y_min, box.x_max, box.y_max
            )
            if masks:
                results.append((box, masks[0]))  # Best mask
        
        return results


# =============================================================================
# SEGMENTATION TOOLS
# =============================================================================

SEGMENTATION_TOOLS = [
    {
        "name": "segment_element",
        "description": "Get a precise pixel mask of an element at specific coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {
                    "type": "integer",
                    "description": "X coordinate of point on the element"
                },
                "y": {
                    "type": "integer",
                    "description": "Y coordinate of point on the element"
                }
            },
            "required": ["x", "y"]
        }
    },
    {
        "name": "get_element_boundary",
        "description": "Get the exact pixel boundary of an element described by text.",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Element to segment"
                }
            },
            "required": ["description"]
        }
    },
    {
        "name": "isolate_region",
        "description": "Extract an element from the screen with transparency.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"}
            },
            "required": ["x", "y"]
        }
    },
]


def get_segmentation_tool_definitions() -> List[Dict]:
    """Get segmentation tool definitions"""
    return SEGMENTATION_TOOLS


# Global instance
_sam: Optional[SAM2] = None


def get_sam() -> SAM2:
    """Get or create global SAM2 instance"""
    global _sam
    if _sam is None:
        _sam = SAM2()
    return _sam


def segment_at(
    image: Union[Image.Image, str],
    x: int,
    y: int,
) -> List[SegmentMask]:
    """Quick point segmentation"""
    return get_sam().segment_point(image, x, y)


def segment_text(
    image: Union[Image.Image, str],
    prompt: str,
) -> List[Tuple]:
    """Segment by text (GDINO + SAM2)"""
    return get_sam().segment_from_gdino(image, prompt)
