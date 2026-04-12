"""
CLIP Model Integration

OpenAI's CLIP (Contrastive Language-Image Pre-training) for:
- Image-text similarity/embeddings
- Zero-shot image classification
- Image-text retrieval
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from ..base import VLMBase, VLMOutput

logger = logging.getLogger(__name__)


class CLIP(VLMBase):
    """
    CLIP Image-Text Embedding Model
    
    For embedding-based tasks:
    - Image-text similarity scoring
    - Zero-shot classification
    - Image/text retrieval
    
    Example:
        clip = CLIP()
        
        # Get embeddings
        img_emb = clip.encode_image(image)
        txt_emb = clip.encode_text(["a dog", "a cat"])
        
        # Zero-shot classification
        result = clip.classify(image, ["dog", "cat", "bird"])
        print(result.answer)  # "dog"
    """
    
    MODEL_NAME = "clip"
    HF_MODEL_ID = "timm/vit_base_patch32_clip_224.openai"
    SUPPORTED_TASKS = ["embedding", "classify", "similarity", "retrieval"]
    VRAM_REQUIREMENT_GB = 0.5
    
    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "float16",
        use_4bit: bool = False,
        max_memory: Optional[Dict[str, str]] = None,
        model_id: Optional[str] = None,
    ):
        super().__init__(device, dtype, use_4bit, max_memory)
        self.model_id = model_id or self.HF_MODEL_ID
        self.image_model = None
        self.text_model = None
    
    def load(self) -> None:
        if self._loaded:
            return
        
        import torch
        
        logger.info(f"Loading CLIP from {self.model_id}")
        
        try:
            # Try using transformers CLIP
            from transformers import CLIPProcessor, CLIPModel
            
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.model.to(self.device)
            self.model.eval()
            
        except ImportError:
            # Fallback to timm
            import timm
            
            self.image_model = timm.create_model(self.model_id, pretrained=True)
            self.image_model.to(self.device)
            self.image_model.eval()
            self.processor = None
        
        self._loaded = True
        logger.info("CLIP loaded successfully")
    
    def __call__(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "",
        task: str = "classify",
        **kwargs
    ) -> VLMOutput:
        self.ensure_loaded()
        
        if task == "embedding":
            return self.encode_image(image)
        elif task == "similarity":
            texts = kwargs.get("texts", [prompt])
            return self.similarity(image, texts)
        else:
            labels = prompt.split(",") if prompt else kwargs.get("labels", [])
            return self.classify(image, labels)
    
    def encode_image(self, image: Union[Image.Image, np.ndarray, str]) -> VLMOutput:
        """Get image embedding"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        import torch
        
        if self.processor:
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                embedding = self.model.get_image_features(**inputs)
                embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        else:
            # timm model
            from timm.data import resolve_data_config, create_transform
            config = resolve_data_config({}, model=self.image_model)
            transform = create_transform(**config)
            
            img_tensor = transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                embedding = self.image_model(img_tensor)
        
        return VLMOutput(
            raw_output=embedding.cpu().numpy(),
            model_name=self.MODEL_NAME,
            task="embedding",
        )
    
    def encode_text(self, texts: List[str]) -> np.ndarray:
        """Get text embeddings"""
        self.ensure_loaded()
        
        import torch
        
        if not self.processor:
            raise RuntimeError("Text encoding requires transformers CLIP")
        
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            embeddings = self.model.get_text_features(**inputs)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        
        return embeddings.cpu().numpy()
    
    def classify(
        self,
        image: Union[Image.Image, np.ndarray, str],
        labels: List[str],
    ) -> VLMOutput:
        """Zero-shot image classification"""
        self.ensure_loaded()
        image = self._load_image(image)
        
        import torch
        
        if not self.processor:
            raise RuntimeError("Classification requires transformers CLIP")
        
        inputs = self.processor(
            text=labels,
            images=image,
            return_tensors="pt",
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits_per_image
            probs = logits.softmax(dim=1)
        
        probs = probs.cpu().numpy()[0]
        best_idx = int(np.argmax(probs))
        
        return VLMOutput(
            answer=labels[best_idx],
            text=f"{labels[best_idx]} ({probs[best_idx]:.2%})",
            raw_output=dict(zip(labels, probs.tolist())),
            model_name=self.MODEL_NAME,
            task="classify",
        )
    
    def similarity(
        self,
        image: Union[Image.Image, np.ndarray, str],
        texts: List[str],
    ) -> VLMOutput:
        """Compute image-text similarity scores"""
        result = self.classify(image, texts)
        return VLMOutput(
            raw_output=result.raw_output,
            model_name=self.MODEL_NAME,
            task="similarity",
        )
