"""
Object Re-Identification Module

Person and object re-identification across different views/cameras.
Supports TransReID/Transformer and OSNet/CNN architectures via flexible backbones.
"""

import gc
import logging
from dataclasses import dataclass, field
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
class ReIDMatch:
    """Match result for a re-id query"""
    identity_id: str
    score: float
    gallery_image_path: Optional[str] = None
    camera_id: Optional[str] = None

@dataclass
class IdentityEntry:
    """Entry in the re-id gallery"""
    id: str
    embeddings: List[np.ndarray] = field(default_factory=list)
    images: List[Any] = field(default_factory=list) # Store paths or thumbnails
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_embedding(self, emb: np.ndarray):
        self.embeddings.append(emb)

    @property
    def representative_embedding(self) -> np.ndarray:
        """Mean embedding"""
        if not self.embeddings:
            return np.zeros(1)
        return np.mean(self.embeddings, axis=0)


# =============================================================================
# FEATURE EXTRACTOR
# =============================================================================

class ReIDFeatureExtractor:
    """
    Extracts discriminative features for Re-ID using TransReID/OSNet logic.
    
    Defaults to using a Vision Transformer (ViT) or ResNet from timm/transformers
    as a robust backbone for embedding extraction.
    """
    
    # Model options
    MODELS = {
        "transreid_vit": "google/vit-base-patch16-224-in21k", # Transformer backbone
        "osnet_resnet": "microsoft/resnet-50", # CNN backbone proxy
        "dinov2": "facebook/dinov2-small", # SOTA self-supervised (excellent for ReID)
    }
    
    def __init__(self, model_name: str = "dinov2", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self._loaded = False
        
    def load(self):
        if self._loaded: return
        
        try:
            from transformers import AutoImageProcessor, AutoModel
            
            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                
            model_id = self.MODELS.get(self.model_name, self.MODELS["dinov2"])
            logger.info(f"Loading ReID backbone: {model_id}")
            
            self._processor = AutoImageProcessor.from_pretrained(model_id)
            self._model = AutoModel.from_pretrained(model_id).to(self.device)
            self._model.eval()
            self._loaded = True
            
        except ImportError:
            logger.error("ReID requires transformers and torch")
            raise
            
    def extract(self, image: Union[Image.Image, np.ndarray, str]) -> np.ndarray:
        """Extract feature vector from image crop"""
        self.load()
        
        if isinstance(image, str):
            image = Image.open(image)
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
        image = image.convert("RGB")
        
        inputs = self._processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self._model(**inputs)
            # Use last hidden state or pooler output
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                emb = outputs.pooler_output
            elif hasattr(outputs, "last_hidden_state"):
                # Global average pooling on token sequence
                emb = outputs.last_hidden_state.mean(dim=1)
            else:
                emb = outputs[0].mean(dim=1)
                
        # Normalize
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy().flatten()


# =============================================================================
# IDENTITY GALLERY
# =============================================================================

class IdentityGallery:
    """
    Manages known identities and performs matching.
    """
    
    def __init__(self):
        self.identities: Dict[str, IdentityEntry] = {}
        self._extractor = None
        
    def _get_extractor(self):
        if self._extractor is None:
            self._extractor = ReIDFeatureExtractor()
        return self._extractor
        
    def register(self, image: Union[Image.Image, str], identity_id: str, metadata: Dict = None):
        """Add a new identity or update existing"""
        extractor = self._get_extractor()
        emb = extractor.extract(image)
        
        if identity_id not in self.identities:
            self.identities[identity_id] = IdentityEntry(id=identity_id)
            
        self.identities[identity_id].add_embedding(emb)
        self.identities[identity_id].images.append(str(image) if isinstance(image, str) else "image_obj")
        if metadata:
            self.identities[identity_id].metadata.update(metadata)
            
        return True
        
    def search(self, image: Union[Image.Image, str], threshold: float = 0.6) -> List[ReIDMatch]:
        """Find matching identities"""
        extractor = self._get_extractor()
        query_emb = extractor.extract(image)
        
        matches = []
        for pid, entry in self.identities.items():
            # Compare with representative embedding
            ref_emb = entry.representative_embedding
            
            # Cosine similarity
            score = np.dot(query_emb, ref_emb)
            
            if score > threshold:
                matches.append(ReIDMatch(
                    identity_id=pid,
                    score=float(score)
                ))
                
        # Sort by score desc
        return sorted(matches, key=lambda x: x.score, reverse=True)


# =============================================================================
# TOOLS
# =============================================================================

REID_TOOLS = [
    {
        "name": "extract_reid_features",
        "description": "Extract distinct feature vector from a person/object image crop.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "find_reid_matches",
        "description": "Find if a person/object has appeared before in the gallery.",
        "parameters": {
            "type": "object",
            "properties": {
                "identity_id": {"type": "string", "description": "Optional: Register as this ID if not found"}
            },
            "required": []
        }
    }
]

def get_reid_tool_definitions() -> List[Dict]:
    return REID_TOOLS


# =============================================================================
# SINGLETON
# =============================================================================

_gallery: Optional[IdentityGallery] = None

def get_gallery() -> IdentityGallery:
    global _gallery
    if _gallery is None:
        _gallery = IdentityGallery()
    return _gallery

def extract_reid_features(image: Any) -> List[float]:
    # Just a helper to expose raw extraction
    gallery = get_gallery()
    return gallery._get_extractor().extract(image).tolist()

def find_reid_matches(image: Any, identity_id: Optional[str] = None) -> List[Dict]:
    gallery = get_gallery()
    matches = gallery.search(image)
    if not matches and identity_id:
        # Auto-register if requested
        gallery.register(image, identity_id)
        return [{"status": "registered_new", "id": identity_id}]
        
    return [{"id": m.identity_id, "score": m.score} for m in matches]
