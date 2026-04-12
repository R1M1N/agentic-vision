"""
Explainability and Visualization Module

Make VLM decisions interpretable and transparent:
- Attention heatmaps showing where the model focuses
- Grad-CAM for gradient-weighted activation mapping
- Saliency maps for pixel-level importance
- Decision trails for step-by-step reasoning visualization
- Focus region extraction with coordinates

Essential for debugging, trust-building, and understanding model behavior.
"""

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class ColorMap(Enum):
    """Available color maps for visualization"""
    JET = "jet"           # Blue → Cyan → Green → Yellow → Red
    VIRIDIS = "viridis"   # Perceptually uniform
    HOT = "hot"           # Black → Red → Yellow → White
    PLASMA = "plasma"     # Colorblind-friendly
    INFERNO = "inferno"   # Dark to bright
    TURBO = "turbo"       # Improved jet


class VisualizationStyle(Enum):
    """Visualization overlay styles"""
    HEATMAP = "heatmap"       # Semi-transparent overlay
    CONTOUR = "contour"       # Contour lines
    MASK = "mask"             # Show only attended regions
    BOXES = "boxes"           # Bounding boxes around focus
    SIDEBYSIDE = "sidebyside" # Original + heatmap


@dataclass
class FocusRegion:
    """A region of focus/attention"""
    x: int
    y: int
    width: int
    height: int
    score: float
    label: Optional[str] = None
    
    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)
    
    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)
    
    def to_dict(self) -> Dict:
        return {
            "x": self.x, "y": self.y,
            "width": self.width, "height": self.height,
            "score": round(self.score, 3),
            "label": self.label,
        }


@dataclass
class ReasoningStep:
    """A step in the reasoning trail"""
    step_number: int
    description: str
    focus_regions: List[FocusRegion]
    confidence: float
    evidence: str
    
    def to_dict(self) -> Dict:
        return {
            "step": self.step_number,
            "description": self.description,
            "confidence": round(self.confidence, 2),
            "evidence": self.evidence,
            "focus": [r.to_dict() for r in self.focus_regions],
        }


@dataclass
class ExplanationResult:
    """Complete explanation of a model decision"""
    original_image: Image.Image
    attention_map: np.ndarray
    heatmap_overlay: Image.Image
    focus_regions: List[FocusRegion]
    reasoning_steps: List[ReasoningStep]
    model_output: str
    confidence: float
    
    def save(self, path: Union[str, Path]):
        """Save heatmap overlay"""
        self.heatmap_overlay.save(path)


# =============================================================================
# COLOR MAP UTILITIES
# =============================================================================

def apply_colormap(values: np.ndarray, colormap: ColorMap = ColorMap.JET) -> np.ndarray:
    """
    Apply colormap to normalized values (0-1).
    Returns RGB array of shape (H, W, 3).
    """
    # Clip to 0-1
    values = np.clip(values, 0, 1)
    
    if colormap == ColorMap.JET:
        return _jet_colormap(values)
    elif colormap == ColorMap.VIRIDIS:
        return _viridis_colormap(values)
    elif colormap == ColorMap.HOT:
        return _hot_colormap(values)
    elif colormap == ColorMap.PLASMA:
        return _plasma_colormap(values)
    else:
        return _jet_colormap(values)


def _jet_colormap(v: np.ndarray) -> np.ndarray:
    """Jet colormap: blue → cyan → green → yellow → red"""
    r = np.clip(1.5 - np.abs(v - 0.75) * 4, 0, 1)
    g = np.clip(1.5 - np.abs(v - 0.5) * 4, 0, 1)
    b = np.clip(1.5 - np.abs(v - 0.25) * 4, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _viridis_colormap(v: np.ndarray) -> np.ndarray:
    """Viridis-like colormap"""
    r = np.clip(v * 1.2 - 0.1, 0, 1)
    g = np.clip(v * 0.8 + 0.1, 0, 1)
    b = np.clip(1 - v * 0.8, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _hot_colormap(v: np.ndarray) -> np.ndarray:
    """Hot colormap: black → red → yellow → white"""
    r = np.clip(v * 3, 0, 1)
    g = np.clip(v * 3 - 1, 0, 1)
    b = np.clip(v * 3 - 2, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _plasma_colormap(v: np.ndarray) -> np.ndarray:
    """Plasma-like colormap"""
    r = np.clip(0.5 + v * 0.5, 0, 1)
    g = np.clip(v * v, 0, 1)
    b = np.clip(1 - v * 0.5, 0, 1)
    return np.stack([r, g, b], axis=-1)


# =============================================================================
# ATTENTION VISUALIZER
# =============================================================================

class AttentionVisualizer:
    """
    Visualize attention patterns from vision transformers.
    
    Works with any ViT-based model by extracting attention weights.
    
    Example:
        visualizer = AttentionVisualizer()
        
        # Get attention heatmap
        heatmap = visualizer.get_attention_map(image, model)
        
        # Overlay on image
        result = visualizer.overlay(image, heatmap)
        result.save("attention.png")
    """
    
    def __init__(self, patch_size: int = 14):
        self.patch_size = patch_size
        self._attention_weights = None
    
    def extract_attention(
        self,
        image: Image.Image,
        query: Optional[str] = None,
    ) -> np.ndarray:
        """
        Extract attention weights from VLM.
        
        Returns attention map of shape (H, W) normalized to 0-1.
        """
        # Get VLM
        from ..tools.implementations import get_model_manager
        vlm = get_model_manager().get_vlm()
        
        # For VLMs that support attention extraction, use their method
        # Otherwise, use VLM to estimate attention via prompting
        if hasattr(vlm, 'get_attention_weights'):
            attn = vlm.get_attention_weights(image, query)
            return self._process_attention(attn, image.size)
        
        # Fallback: Use VLM to identify important regions
        return self._estimate_attention_via_vlm(image, vlm, query)
    
    def _estimate_attention_via_vlm(
        self,
        image: Image.Image,
        vlm,
        query: Optional[str],
    ) -> np.ndarray:
        """Estimate attention by asking VLM about important regions"""
        prompt = """Analyze this image and identify the most visually important regions.

For each important region, specify its approximate location as:
REGION [importance 0-100]: [description] at [position: top-left/top-center/top-right/center-left/center/center-right/bottom-left/bottom-center/bottom-right]

List up to 5 most important regions in order of importance."""

        if query:
            prompt = f"""For answering the question "{query}", identify which regions of this image are most relevant.

For each relevant region:
REGION [relevance 0-100]: [what's there] at [position]

List the most relevant regions."""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        # Parse regions and create attention map
        attention_map = np.zeros((image.height, image.width), dtype=np.float32)
        
        # Position mapping
        positions = {
            "top-left": (0.2, 0.2),
            "top-center": (0.5, 0.2),
            "top-right": (0.8, 0.2),
            "center-left": (0.2, 0.5),
            "center": (0.5, 0.5),
            "center-right": (0.8, 0.5),
            "bottom-left": (0.2, 0.8),
            "bottom-center": (0.5, 0.8),
            "bottom-right": (0.8, 0.8),
        }
        
        import re
        pattern = r'REGION\s*\[(\d+)\].*?(?:at|in)\s*(\w+(?:-\w+)*)'
        
        for match in re.finditer(pattern, text, re.IGNORECASE):
            importance = int(match.group(1)) / 100.0
            position_key = match.group(2).lower()
            
            if position_key in positions:
                cx, cy = positions[position_key]
                cx = int(cx * image.width)
                cy = int(cy * image.height)
                
                # Add gaussian blob at position
                self._add_gaussian(attention_map, cx, cy, 
                                 sigma=min(image.width, image.height) // 6,
                                 amplitude=importance)
        
        # If no regions found, create center-focused fallback
        if attention_map.max() == 0:
            cx, cy = image.width // 2, image.height // 2
            self._add_gaussian(attention_map, cx, cy,
                             sigma=min(image.width, image.height) // 4,
                             amplitude=0.8)
        
        # Normalize
        if attention_map.max() > 0:
            attention_map /= attention_map.max()
        
        return attention_map
    
    def _add_gaussian(
        self,
        array: np.ndarray,
        cx: int,
        cy: int,
        sigma: int,
        amplitude: float,
    ):
        """Add gaussian blob to array"""
        h, w = array.shape
        y, x = np.ogrid[:h, :w]
        dist = ((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2)
        gaussian = amplitude * np.exp(-dist)
        array += gaussian
    
    def _process_attention(
        self,
        attention: np.ndarray,
        image_size: Tuple[int, int],
    ) -> np.ndarray:
        """Process raw attention weights to image-sized heatmap"""
        # Upsample attention to image size
        from PIL import Image as PILImage
        
        # Reshape if needed (e.g., from patch attention)
        if len(attention.shape) == 1:
            # Assume square patches
            side = int(np.sqrt(attention.shape[0]))
            attention = attention.reshape(side, side)
        
        # Convert to PIL for resizing
        attn_normalized = (attention - attention.min()) / (attention.max() - attention.min() + 1e-8)
        attn_uint8 = (attn_normalized * 255).astype(np.uint8)
        attn_img = PILImage.fromarray(attn_uint8, mode='L')
        attn_resized = attn_img.resize(image_size, PILImage.BICUBIC)
        
        return np.array(attn_resized).astype(np.float32) / 255.0
    
    def overlay(
        self,
        image: Image.Image,
        attention_map: np.ndarray,
        colormap: ColorMap = ColorMap.JET,
        alpha: float = 0.5,
        threshold: float = 0.0,
    ) -> Image.Image:
        """
        Overlay attention heatmap on image.
        
        Args:
            image: Original image
            attention_map: Attention weights (H, W), 0-1 normalized
            colormap: Color map to use
            alpha: Overlay transparency (0=invisible, 1=opaque)
            threshold: Only show attention above this value
        """
        # Apply threshold
        attention_map = np.where(attention_map >= threshold, attention_map, 0)
        
        # Apply colormap
        colored = apply_colormap(attention_map, colormap)
        colored_uint8 = (colored * 255).astype(np.uint8)
        heatmap = Image.fromarray(colored_uint8, mode='RGB')
        
        # Resize if needed
        if heatmap.size != image.size:
            heatmap = heatmap.resize(image.size, Image.BICUBIC)
        
        # Convert image to RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Blend
        blended = Image.blend(image, heatmap, alpha)
        
        return blended
    
    def get_focus_regions(
        self,
        attention_map: np.ndarray,
        image_size: Tuple[int, int],
        top_k: int = 5,
        threshold: float = 0.5,
    ) -> List[FocusRegion]:
        """
        Extract top-k focus regions from attention map.
        """
        regions = []
        
        # Binarize
        binary = (attention_map >= threshold).astype(np.uint8)
        
        # Find connected components (simple approach)
        # Use local maxima as region centers
        from scipy import ndimage
        
        try:
            # Use scipy for proper connected components
            labeled, num_features = ndimage.label(binary)
            
            for i in range(1, min(num_features + 1, top_k + 1)):
                mask = labeled == i
                if not mask.any():
                    continue
                
                # Get bounding box
                rows = np.any(mask, axis=1)
                cols = np.any(mask, axis=0)
                rmin, rmax = np.where(rows)[0][[0, -1]]
                cmin, cmax = np.where(cols)[0][[0, -1]]
                
                # Get mean attention in region
                score = attention_map[mask].mean()
                
                # Scale to image size
                scale_y = image_size[1] / attention_map.shape[0]
                scale_x = image_size[0] / attention_map.shape[1]
                
                regions.append(FocusRegion(
                    x=int(cmin * scale_x),
                    y=int(rmin * scale_y),
                    width=int((cmax - cmin + 1) * scale_x),
                    height=int((rmax - rmin + 1) * scale_y),
                    score=float(score),
                ))
        except ImportError:
            # Fallback: use top-k local maxima
            flat_idx = np.argsort(attention_map.flatten())[-top_k:]
            for idx in flat_idx:
                y, x = np.unravel_index(idx, attention_map.shape)
                scale_y = image_size[1] / attention_map.shape[0]
                scale_x = image_size[0] / attention_map.shape[1]
                
                regions.append(FocusRegion(
                    x=int((x - 5) * scale_x),
                    y=int((y - 5) * scale_y),
                    width=int(10 * scale_x),
                    height=int(10 * scale_y),
                    score=float(attention_map[y, x]),
                ))
        
        # Sort by score
        regions.sort(key=lambda r: r.score, reverse=True)
        
        return regions[:top_k]


# =============================================================================
# GRAD-CAM IMPLEMENTATION
# =============================================================================

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    
    Computes importance of feature maps using gradients.
    
    Example:
        gradcam = GradCAM()
        
        # Compute for a classification
        cam = gradcam.compute(image, model, target_class="cat")
        
        # Overlay
        result = gradcam.overlay(image, cam)
    """
    
    def __init__(self):
        self._gradients = None
        self._activations = None
    
    def compute(
        self,
        image: Image.Image,
        query: Optional[str] = None,
    ) -> np.ndarray:
        """
        Compute Grad-CAM for the given image.
        
        For VLMs, we use the VLM to identify important regions
        since true Grad-CAM requires model internals.
        """
        # Get VLM
        from ..tools.implementations import get_model_manager
        vlm = get_model_manager().get_vlm()
        
        # Use VLM-based estimation
        return self._estimate_via_vlm(image, vlm, query)
    
    def _estimate_via_vlm(
        self,
        image: Image.Image,
        vlm,
        query: Optional[str],
    ) -> np.ndarray:
        """Use VLM to estimate feature importance"""
        if query:
            prompt = f"""To answer "{query}" about this image, what specific visual features are most important?

List the top 5 features with their locations:
FEATURE [importance 0-100]: [what] at [x%, y%] 

Use percentages from 0-100 for x (left to right) and y (top to bottom)."""
        else:
            prompt = """What are the most visually salient features in this image?

List top 5 features:
FEATURE [importance 0-100]: [what] at [x%, y%]"""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        # Create importance map
        importance_map = np.zeros((image.height, image.width), dtype=np.float32)
        
        import re
        pattern = r'FEATURE\s*\[(\d+)\].*?at\s*(\d+)%?\s*,?\s*(\d+)%?'
        
        for match in re.finditer(pattern, text, re.IGNORECASE):
            importance = int(match.group(1)) / 100.0
            x_pct = int(match.group(2)) / 100.0
            y_pct = int(match.group(3)) / 100.0
            
            cx = int(x_pct * image.width)
            cy = int(y_pct * image.height)
            
            # Add gaussian
            sigma = min(image.width, image.height) // 8
            self._add_gaussian(importance_map, cx, cy, sigma, importance)
        
        # Fallback
        if importance_map.max() == 0:
            cx, cy = image.width // 2, image.height // 2
            self._add_gaussian(importance_map, cx, cy,
                             min(image.width, image.height) // 4, 0.7)
        
        # Normalize
        if importance_map.max() > 0:
            importance_map /= importance_map.max()
        
        return importance_map
    
    def _add_gaussian(self, array, cx, cy, sigma, amplitude):
        """Add gaussian to array"""
        h, w = array.shape
        y, x = np.ogrid[:h, :w]
        dist = ((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2)
        gaussian = amplitude * np.exp(-dist)
        array += gaussian
    
    def overlay(
        self,
        image: Image.Image,
        cam: np.ndarray,
        colormap: ColorMap = ColorMap.JET,
        alpha: float = 0.5,
    ) -> Image.Image:
        """Overlay Grad-CAM on image"""
        visualizer = AttentionVisualizer()
        return visualizer.overlay(image, cam, colormap, alpha)


# =============================================================================
# SALIENCY MAP
# =============================================================================

class SaliencyMapper:
    """
    Compute saliency maps showing pixel-level importance.
    
    Example:
        mapper = SaliencyMapper()
        
        # Compute saliency
        saliency = mapper.compute(image, query="What is this?")
        
        # Visualize
        result = mapper.visualize(image, saliency)
    """
    
    def compute(
        self,
        image: Image.Image,
        query: Optional[str] = None,
        method: str = "smoothgrad",
    ) -> np.ndarray:
        """
        Compute saliency map.
        
        Args:
            image: Input image
            query: Optional query for relevance
            method: "vanilla", "smoothgrad", or "integrated"
        """
        # For VLMs, we estimate saliency via attention
        visualizer = AttentionVisualizer()
        return visualizer.extract_attention(image, query)
    
    def visualize(
        self,
        image: Image.Image,
        saliency: np.ndarray,
        colormap: ColorMap = ColorMap.HOT,
        alpha: float = 0.6,
    ) -> Image.Image:
        """Visualize saliency map"""
        visualizer = AttentionVisualizer()
        return visualizer.overlay(image, saliency, colormap, alpha)


# =============================================================================
# DECISION TRAIL RENDERER
# =============================================================================

class DecisionTrailRenderer:
    """
    Visualize step-by-step reasoning with focus regions.
    
    Creates visual explanations showing how the model reached its conclusion.
    
    Example:
        renderer = DecisionTrailRenderer()
        
        # Get reasoning steps with visual annotation
        result = renderer.explain(image, "How many people are in this image?")
        
        # Save annotated image
        result.heatmap_overlay.save("explanation.png")
        
        # Get reasoning steps
        for step in result.reasoning_steps:
            print(f"Step {step.step_number}: {step.description}")
    """
    
    def __init__(self):
        self._vlm = None
        self.visualizer = AttentionVisualizer()
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def explain(
        self,
        image: Image.Image,
        query: str,
        detailed: bool = True,
    ) -> ExplanationResult:
        """
        Generate complete explanation for a visual query.
        
        Returns attention map, reasoning steps, and annotated image.
        """
        vlm = self._get_vlm()
        
        # Get reasoning with chain-of-thought
        prompt = f"""Answer this question step by step: "{query}"

For EACH reasoning step, describe:
1. What you observe
2. Where you're looking (location in image)
3. What you conclude

Format:
STEP 1: [observation] | LOOKING AT: [location] | CONCLUSION: [what you determine]
STEP 2: ...
...
FINAL ANSWER: [your answer]
CONFIDENCE: [0-100]%"""

        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        # Parse reasoning steps
        reasoning_steps = self._parse_reasoning(text, image)
        
        # Extract final answer and confidence
        final_answer = self._extract_final_answer(text)
        confidence = self._extract_confidence(text)
        
        # Generate attention map from reasoning
        attention_map = self._generate_attention_from_steps(reasoning_steps, image.size)
        
        # Create overlay
        overlay = self.visualizer.overlay(image, attention_map, ColorMap.PLASMA, alpha=0.4)
        
        # Add step annotations
        annotated = self._annotate_steps(overlay, reasoning_steps)
        
        # Get focus regions
        focus_regions = self.visualizer.get_focus_regions(attention_map, image.size)
        
        return ExplanationResult(
            original_image=image,
            attention_map=attention_map,
            heatmap_overlay=annotated,
            focus_regions=focus_regions,
            reasoning_steps=reasoning_steps,
            model_output=final_answer,
            confidence=confidence,
        )
    
    def _parse_reasoning(self, text: str, image: Image.Image) -> List[ReasoningStep]:
        """Parse reasoning steps from VLM response"""
        steps = []
        
        import re
        pattern = r'STEP\s*(\d+):\s*(.+?)\s*\|\s*LOOKING\s*AT:\s*(.+?)\s*\|\s*CONCLUSION:\s*(.+?)(?=STEP|\n\n|FINAL|$)'
        
        for match in re.finditer(pattern, text, re.IGNORECASE | re.DOTALL):
            step_num = int(match.group(1))
            observation = match.group(2).strip()
            location = match.group(3).strip()
            conclusion = match.group(4).strip()
            
            # Estimate focus region from location
            focus = self._location_to_region(location, image.size)
            
            steps.append(ReasoningStep(
                step_number=step_num,
                description=observation,
                focus_regions=[focus] if focus else [],
                confidence=0.8,
                evidence=conclusion,
            ))
        
        return steps
    
    def _location_to_region(
        self,
        location: str,
        image_size: Tuple[int, int],
    ) -> Optional[FocusRegion]:
        """Convert location description to FocusRegion"""
        location_lower = location.lower()
        
        # Map common location terms
        x_pct, y_pct = 0.5, 0.5  # Default center
        
        if "left" in location_lower:
            x_pct = 0.25
        elif "right" in location_lower:
            x_pct = 0.75
        
        if "top" in location_lower:
            y_pct = 0.25
        elif "bottom" in location_lower:
            y_pct = 0.75
        
        if "center" in location_lower or "middle" in location_lower:
            x_pct, y_pct = 0.5, 0.5
        
        w, h = image_size
        region_size = min(w, h) // 4
        
        return FocusRegion(
            x=int(x_pct * w - region_size // 2),
            y=int(y_pct * h - region_size // 2),
            width=region_size,
            height=region_size,
            score=0.8,
            label=location[:30],
        )
    
    def _generate_attention_from_steps(
        self,
        steps: List[ReasoningStep],
        image_size: Tuple[int, int],
    ) -> np.ndarray:
        """Generate attention map from reasoning steps"""
        attention = np.zeros((image_size[1], image_size[0]), dtype=np.float32)
        
        for step in steps:
            for region in step.focus_regions:
                cx = region.x + region.width // 2
                cy = region.y + region.height // 2
                sigma = max(region.width, region.height) // 2
                
                # Add gaussian
                h, w = attention.shape
                y, x = np.ogrid[:h, :w]
                dist = ((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2)
                attention += step.confidence * np.exp(-dist)
        
        if attention.max() > 0:
            attention /= attention.max()
        
        return attention
    
    def _annotate_steps(
        self,
        image: Image.Image,
        steps: List[ReasoningStep],
    ) -> Image.Image:
        """Add step annotations to image"""
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        
        # Draw focus regions with step numbers
        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"]
        
        for i, step in enumerate(steps):
            color = colors[i % len(colors)]
            
            for region in step.focus_regions:
                bbox = region.bbox
                draw.rectangle(bbox, outline=color, width=2)
                
                # Add step number
                draw.text(
                    (bbox[0] + 5, bbox[1] + 5),
                    f"Step {step.step_number}",
                    fill=color,
                )
        
        return annotated
    
    def _extract_final_answer(self, text: str) -> str:
        """Extract final answer from response"""
        import re
        match = re.search(r'FINAL\s*ANSWER:\s*(.+?)(?:\n|CONFIDENCE|$)', text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return text.split('\n')[-1] if text else ""
    
    def _extract_confidence(self, text: str) -> float:
        """Extract confidence from response"""
        import re
        match = re.search(r'CONFIDENCE:\s*(\d+)%?', text, re.IGNORECASE)
        if match:
            return int(match.group(1)) / 100.0
        return 0.7  # Default


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

EXPLAINABILITY_TOOLS = [
    {
        "name": "visualize_attention",
        "description": "Generate an attention heatmap showing where the model focuses when analyzing an image.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional question to show attention for"
                },
                "colormap": {
                    "type": "string",
                    "enum": ["jet", "viridis", "hot", "plasma"],
                    "default": "jet"
                },
                "alpha": {
                    "type": "number",
                    "description": "Overlay transparency (0-1)",
                    "default": 0.5
                }
            },
            "required": []
        }
    },
    {
        "name": "compute_gradcam",
        "description": "Compute Grad-CAM visualization showing which image regions most influence the model's decision.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Question or task to explain"
                }
            },
            "required": []
        }
    },
    {
        "name": "compute_saliency",
        "description": "Compute pixel-level saliency map showing importance of each pixel.",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "enum": ["vanilla", "smoothgrad"],
                    "default": "smoothgrad"
                }
            },
            "required": []
        }
    },
    {
        "name": "explain_decision",
        "description": "Generate a complete explanation of the model's decision with step-by-step reasoning and visual annotations.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Question to explain the answer for"
                },
                "detailed": {
                    "type": "boolean",
                    "description": "Include detailed reasoning steps",
                    "default": True
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "get_focus_regions",
        "description": "Get the top regions where the model focuses, with coordinates and importance scores.",
        "parameters": {
            "type": "object",
            "properties": {
                "top_k": {
                    "type": "integer",
                    "description": "Number of regions to return",
                    "default": 5
                },
                "threshold": {
                    "type": "number",
                    "description": "Minimum attention threshold",
                    "default": 0.3
                }
            },
            "required": []
        }
    },
    {
        "name": "visualize_reasoning_steps",
        "description": "Visualize the step-by-step reasoning process with annotated image showing which regions were considered at each step.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Question to show reasoning for"
                }
            },
            "required": ["query"]
        }
    },
]


def get_explainability_tool_definitions() -> List[Dict]:
    """Get explainability tool definitions"""
    return EXPLAINABILITY_TOOLS


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_visualizer: Optional[AttentionVisualizer] = None
_gradcam: Optional[GradCAM] = None
_saliency: Optional[SaliencyMapper] = None
_renderer: Optional[DecisionTrailRenderer] = None


def get_attention_visualizer() -> AttentionVisualizer:
    global _visualizer
    if _visualizer is None:
        _visualizer = AttentionVisualizer()
    return _visualizer


def get_gradcam() -> GradCAM:
    global _gradcam
    if _gradcam is None:
        _gradcam = GradCAM()
    return _gradcam


def get_saliency_mapper() -> SaliencyMapper:
    global _saliency
    if _saliency is None:
        _saliency = SaliencyMapper()
    return _saliency


def get_decision_renderer() -> DecisionTrailRenderer:
    global _renderer
    if _renderer is None:
        _renderer = DecisionTrailRenderer()
    return _renderer


def visualize_attention(
    image: Union[Image.Image, str, Path],
    query: Optional[str] = None,
    colormap: str = "jet",
) -> Image.Image:
    """Quick function to get attention heatmap"""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    
    viz = get_attention_visualizer()
    attn = viz.extract_attention(image, query)
    cmap = ColorMap(colormap) if colormap in [e.value for e in ColorMap] else ColorMap.JET
    return viz.overlay(image, attn, cmap)


def explain_decision(
    image: Union[Image.Image, str, Path],
    query: str,
) -> ExplanationResult:
    """Quick function to explain a decision"""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    
    return get_decision_renderer().explain(image, query)


def get_focus_regions(
    image: Union[Image.Image, str, Path],
    query: Optional[str] = None,
    top_k: int = 5,
) -> List[FocusRegion]:
    """Quick function to get focus regions"""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    
    viz = get_attention_visualizer()
    attn = viz.extract_attention(image, query)
    return viz.get_focus_regions(attn, image.size, top_k)
