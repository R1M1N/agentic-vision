"""
Privacy and Security Module

Detect and protect sensitive information on screen.
"""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)


class SensitivityLevel(Enum):
    """Sensitivity levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class SensitiveRegion:
    """A region containing sensitive content"""
    type: str  # password, credit_card, ssn, email, phone, api_key, etc.
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    sensitivity: SensitivityLevel
    description: str
    confidence: float = 1.0
    
    def to_dict(self) -> Dict:
        return {
            "type": self.type,
            "bbox": self.bbox,
            "sensitivity": self.sensitivity.value,
            "description": self.description,
            "confidence": self.confidence,
        }


class PrivacyDetector:
    """
    Detects sensitive information on screen.
    
    Example:
        detector = PrivacyDetector()
        
        # Check for sensitive content
        regions = detector.detect(screenshot)
        for region in regions:
            print(f"{region.type}: {region.sensitivity.value}")
        
        # Get safe capture
        safe_image = detector.redact(screenshot)
    """
    
    # Patterns for common sensitive data
    PATTERNS = {
        "credit_card": r'\b(?:\d{4}[\s-]?){4}\b',
        "ssn": r'\b\d{3}[\s-]?\d{2}[\s-]?\d{4}\b',
        "phone": r'\b(?:\+\d{1,3}[\s-]?)?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}\b',
        "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        "api_key": r'\b(?:api[_-]?key|token|secret)[:\s]*[\'"]?[A-Za-z0-9_-]{20,}[\'"]?\b',
        "password_visible": r'(?:password|passwd|pwd)[:\s]*[\S]+',
    }
    
    # Keywords indicating sensitive context
    SENSITIVE_KEYWORDS = [
        "password", "passwd", "secret", "credit card", "card number",
        "cvv", "cvc", "ssn", "social security", "bank account",
        "routing number", "api key", "token", "private key",
        "certificate", "credentials", "login", "signin",
    ]
    
    def __init__(self):
        self._vlm = None
        self._ocr = None
    
    def _get_vlm(self):
        """Get VLM"""
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def _get_ocr(self):
        """Get OCR"""
        if self._ocr is None:
            from ..tools.implementations import get_model_manager
            self._ocr = get_model_manager().get_ocr()
        return self._ocr
    
    def detect(
        self,
        image: Image.Image,
        sensitivity_threshold: SensitivityLevel = SensitivityLevel.MEDIUM,
    ) -> List[SensitiveRegion]:
        """
        Detect sensitive regions in image.
        
        Args:
            image: Screen image
            sensitivity_threshold: Minimum sensitivity to report
            
        Returns:
            List of sensitive regions
        """
        regions = []
        
        # 1. Visual detection using VLM
        vlm = self._get_vlm()
        result = vlm.query(
            image,
            """Identify any sensitive information visible on screen:
1. Password fields (masked or visible)
2. Credit card numbers
3. Personal information (SSN, phone, email)
4. API keys or tokens
5. Login forms
6. Banking/financial information

For each, describe: type, location (top/center/bottom, left/center/right), and sensitivity (low/medium/high/critical)."""
        )
        
        text = result.answer or result.text
        regions.extend(self._parse_vlm_detections(text, image.size))
        
        # 2. Pattern-based detection on OCR text
        try:
            ocr = self._get_ocr()
            if hasattr(ocr, 'ocr'):
                ocr_result = ocr.ocr(image)
                ocr_text = ocr_result.text if hasattr(ocr_result, 'text') else str(ocr_result)
            else:
                ocr_result = ocr.query(image, "Extract all text from this image.")
                ocr_text = ocr_result.answer or ocr_result.text
            
            regions.extend(self._pattern_detection(ocr_text, image.size))
        except Exception as e:
            logger.warning(f"OCR-based detection failed: {e}")
        
        # Filter by threshold
        threshold_order = [SensitivityLevel.LOW, SensitivityLevel.MEDIUM, 
                          SensitivityLevel.HIGH, SensitivityLevel.CRITICAL]
        threshold_idx = threshold_order.index(sensitivity_threshold)
        
        filtered = [r for r in regions 
                   if threshold_order.index(r.sensitivity) >= threshold_idx]
        
        return filtered
    
    def _parse_vlm_detections(
        self,
        text: str,
        size: Tuple[int, int],
    ) -> List[SensitiveRegion]:
        """Parse VLM detection output"""
        regions = []
        
        # Check for sensitive content
        text_lower = text.lower()
        
        type_sensitivity = {
            "password": SensitivityLevel.CRITICAL,
            "credit card": SensitivityLevel.CRITICAL,
            "api key": SensitivityLevel.CRITICAL,
            "token": SensitivityLevel.HIGH,
            "ssn": SensitivityLevel.CRITICAL,
            "social security": SensitivityLevel.CRITICAL,
            "login": SensitivityLevel.MEDIUM,
            "email": SensitivityLevel.LOW,
            "phone": SensitivityLevel.LOW,
            "bank": SensitivityLevel.HIGH,
        }
        
        for stype, sensitivity in type_sensitivity.items():
            if stype in text_lower:
                # Estimate position from text
                bbox = self._estimate_position(text_lower, stype, size)
                regions.append(SensitiveRegion(
                    type=stype,
                    bbox=bbox,
                    sensitivity=sensitivity,
                    description=f"Detected {stype} on screen",
                ))
        
        return regions
    
    def _pattern_detection(
        self,
        text: str,
        size: Tuple[int, int],
    ) -> List[SensitiveRegion]:
        """Detect patterns in text"""
        regions = []
        
        pattern_sensitivity = {
            "credit_card": SensitivityLevel.CRITICAL,
            "ssn": SensitivityLevel.CRITICAL,
            "email": SensitivityLevel.LOW,
            "phone": SensitivityLevel.LOW,
            "api_key": SensitivityLevel.CRITICAL,
            "password_visible": SensitivityLevel.CRITICAL,
        }
        
        for name, pattern in self.PATTERNS.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                regions.append(SensitiveRegion(
                    type=name,
                    bbox=(size[0] // 4, size[1] // 4, size[0] // 2, size[1] // 2),
                    sensitivity=pattern_sensitivity.get(name, SensitivityLevel.MEDIUM),
                    description=f"Pattern match: {name}",
                ))
        
        return regions
    
    def _estimate_position(
        self,
        text: str,
        keyword: str,
        size: Tuple[int, int],
    ) -> Tuple[int, int, int, int]:
        """Estimate position from description"""
        # Simple heuristic based on position words
        x, y = size[0] // 2, size[1] // 2
        w, h = size[0] // 3, 50
        
        if "top" in text:
            y = size[1] // 4
        elif "bottom" in text:
            y = 3 * size[1] // 4
        
        if "left" in text:
            x = size[0] // 4
        elif "right" in text:
            x = 3 * size[0] // 4
        
        return (x - w // 2, y - h // 2, w, h)
    
    def redact(
        self,
        image: Image.Image,
        regions: Optional[List[SensitiveRegion]] = None,
        method: str = "blur",  # blur, pixelate, black
    ) -> Image.Image:
        """
        Redact sensitive regions from image.
        
        Args:
            image: Input image
            regions: Regions to redact (auto-detect if None)
            method: Redaction method
            
        Returns:
            Redacted image
        """
        if regions is None:
            regions = self.detect(image)
        
        result = image.copy()
        
        for region in regions:
            x, y, w, h = region.bbox
            
            # Extract region
            box = (x, y, x + w, y + h)
            box = (
                max(0, box[0]),
                max(0, box[1]),
                min(result.width, box[2]),
                min(result.height, box[3]),
            )
            
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            
            region_img = result.crop(box)
            
            if method == "blur":
                # Heavy blur
                region_img = region_img.filter(ImageFilter.GaussianBlur(radius=20))
            elif method == "pixelate":
                # Pixelate
                small = region_img.resize((8, 8), Image.NEAREST)
                region_img = small.resize(region_img.size, Image.NEAREST)
            else:  # black
                region_img = Image.new('RGB', region_img.size, (0, 0, 0))
            
            result.paste(region_img, box[:2])
        
        return result
    
    def is_safe(
        self,
        image: Image.Image,
        threshold: SensitivityLevel = SensitivityLevel.HIGH,
    ) -> Tuple[bool, List[SensitiveRegion]]:
        """
        Check if image is safe to process/store.
        
        Returns:
            (is_safe, detected_regions)
        """
        regions = self.detect(image, threshold)
        is_safe = len(regions) == 0
        return is_safe, regions
    
    def safe_capture(
        self,
        auto_redact: bool = True,
    ) -> Image.Image:
        """
        Capture screen with automatic redaction.
        """
        from ..tools.implementations import _capture_screen
        image = _capture_screen()
        
        if auto_redact:
            regions = self.detect(image)
            if regions:
                image = self.redact(image, regions)
        
        return image


# =============================================================================
# PRIVACY TOOLS
# =============================================================================

PRIVACY_TOOLS = [
    {
        "name": "detect_sensitive",
        "description": "Detect sensitive information (passwords, credit cards, PII) on screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "sensitivity": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"],
                    "description": "Minimum sensitivity level to report",
                    "default": "medium"
                }
            },
            "required": []
        }
    },
    {
        "name": "capture_safely",
        "description": "Capture screen with automatic redaction of sensitive content.",
        "parameters": {
            "type": "object",
            "properties": {
                "redact_method": {
                    "type": "string",
                    "enum": ["blur", "pixelate", "black"],
                    "default": "blur"
                }
            },
            "required": []
        }
    },
    {
        "name": "is_screen_safe",
        "description": "Check if current screen is safe to capture/process.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
]


def get_privacy_tool_definitions() -> List[Dict]:
    """Get privacy tool definitions"""
    return PRIVACY_TOOLS


# Global detector
_detector: Optional[PrivacyDetector] = None


def get_detector() -> PrivacyDetector:
    """Get or create detector"""
    global _detector
    if _detector is None:
        _detector = PrivacyDetector()
    return _detector


def detect_sensitive(image: Image.Image) -> List[SensitiveRegion]:
    """Quick detection"""
    return get_detector().detect(image)


def redact(image: Image.Image) -> Image.Image:
    """Quick redaction"""
    return get_detector().redact(image)
