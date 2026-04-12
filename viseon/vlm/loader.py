"""
VLM Model Loader with 4-bit Quantization Support

Provides unified loading interface for all VLM models with:
- Automatic 4-bit quantization via bitsandbytes
- VRAM management and model swapping
- Device mapping for multi-GPU support
"""

import gc
import logging
from typing import Any, Dict, List, Optional, Type, Union

logger = logging.getLogger(__name__)


# Model registry with metadata
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "florence2": {
        "hf_id": "microsoft/Florence-2-large",
        "class": "Florence2",
        "module": "viseon.vlm.models.florence2",
        "vram_gb": 1.0,
        "vram_4bit_gb": 0.8,
        "tasks": ["detect", "segment", "caption", "grounding", "ocr"],
        "description": "Zero-shot detection, grounding, and segmentation",
    },
    "moondream3": {
        "hf_id": "moondream/moondream3-preview",
        "class": "Moondream3",
        "module": "viseon.vlm.models.moondream3",
        "vram_gb": 8.0,
        "vram_4bit_gb": 4.0,
        "tasks": ["query", "caption", "point", "detect"],
        "description": "VQA, captioning, and object localization (9B MoE)",
    },
    "hunyuan_ocr": {
        "hf_id": "tencent/HunyuanOCR",
        "class": "HunyuanOCR",
        "module": "viseon.vlm.models.hunyuan_ocr",
        "vram_gb": 2.0,
        "vram_4bit_gb": 1.0,
        "tasks": ["ocr", "table", "formula", "layout"],
        "description": "SOTA OCR with 32 language support",
    },
    "dots_ocr": {
        "hf_id": "rednote-hilab/dots.ocr",
        "class": "DotsOCR",
        "module": "viseon.vlm.models.dots_ocr",
        "vram_gb": 3.0,
        "vram_4bit_gb": 1.5,
        "tasks": ["ocr", "layout", "table", "formula"],
        "description": "Document layout parsing and OCR",
    },
    "qwen_vl": {
        "hf_id": "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit",
        "class": "QwenVL",
        "module": "viseon.vlm.models.qwen_vl",
        "vram_gb": 6.0,
        "vram_4bit_gb": 2.0,
        "tasks": ["query", "caption", "ocr", "grounding"],
        "description": "General-purpose VLM",
    },
    "qwen3_vl_thinking": {
        "hf_id": "unsloth/Qwen3-VL-4B-Thinking-unsloth-bnb-4bit",
        "class": "QwenVL",
        "module": "viseon.vlm.models.qwen_vl",
        "vram_gb": 8.0,
        "vram_4bit_gb": 2.5,
        "tasks": ["query", "reasoning", "caption"],
        "description": "Reasoning VLM with chain-of-thought",
    },
    "fara": {
        "hf_id": "microsoft/Fara-7B",
        "class": "Fara",
        "module": "viseon.vlm.models.fara",
        "vram_gb": 14.0,
        "vram_4bit_gb": 4.0,
        "tasks": ["gui", "computer_use", "web_automation", "agent"],
        "description": "GUI agent for computer use",
    },
    "ui_tars": {
        "hf_id": "ByteDance-Seed/UI-TARS-1.5-7B",
        "class": "UITARS",
        "module": "viseon.vlm.models.ui_tars",
        "vram_gb": 14.0,
        "vram_4bit_gb": 4.0,
        "tasks": ["gui", "grounding", "screen_understanding"],
        "description": "Screen understanding and GUI grounding",
    },
    "cosmos_reason": {
        "hf_id": "nvidia/Cosmos-Reason2-8B",
        "class": "CosmosReason",
        "module": "viseon.vlm.models.cosmos_reason",
        "vram_gb": 16.0,
        "vram_4bit_gb": 5.0,
        "tasks": ["video", "reasoning", "physical_ai", "robotics"],
        "description": "Physical AI and video reasoning",
    },
    "minicpm_v": {
        "hf_id": "openbmb/MiniCPM-o-2_6-int4",
        "class": "MiniCPMV",
        "module": "viseon.vlm.models.minicpm_v",
        "vram_gb": 8.0,
        "vram_4bit_gb": 4.0,
        "tasks": ["query", "video", "multi_image", "ocr"],
        "description": "Multi-image and video understanding",
    },
    "glm_4v": {
        "hf_id": "zai-org/GLM-4.6V-Flash",
        "class": "GLM4V",
        "module": "viseon.vlm.models.glm_4v",
        "vram_gb": 20.0,
        "vram_4bit_gb": 5.0,
        "tasks": ["function_calling", "query", "generation"],
        "description": "Function calling and multimodal generation",
    },
    "clip": {
        "hf_id": "timm/vit_base_patch32_clip_224.openai",
        "class": "CLIP",
        "module": "viseon.vlm.models.clip",
        "vram_gb": 0.5,
        "vram_4bit_gb": 0.5,
        "tasks": ["embedding", "retrieval", "classification"],
        "description": "Image-text embeddings and retrieval",
    },
    "dream_vla": {
        "hf_id": "Dream-org/Dream-VLA-7B",
        "class": "DreamVLA",
        "module": "viseon.vlm.models.dream_vla",
        "vram_gb": 16.0,
        "vram_4bit_gb": 4.0,
        "tasks": ["robotics", "action", "embodied"],
        "description": "Vision-Language-Action for robotics",
    },
    "lfm2_vl": {
        "hf_id": "LiquidAI/LFM2-VL-3B",
        "class": "LFM2VL",
        "module": "viseon.vlm.models.lfm2_vl",
        "vram_gb": 6.0,
        "vram_4bit_gb": 2.0,
        "tasks": ["query", "caption", "edge"],
        "description": "Edge-optimized VLM",
    },
    "jina_vlm": {
        "hf_id": "jinaai/jina-vlm",
        "class": "JinaVLM",
        "module": "viseon.vlm.models.jina_vlm",
        "vram_gb": 5.0,
        "vram_4bit_gb": 2.0,
        "tasks": ["query", "multilingual", "retrieval"],
        "description": "Multilingual VQA (29 languages)",
    },
    "dolphin_v2": {
        "hf_id": "ByteDance/Dolphin-v2",
        "class": "DolphinV2",
        "module": "viseon.vlm.models.dolphin_v2",
        "vram_gb": 8.0,
        "vram_4bit_gb": 2.5,
        "tasks": ["ocr", "document", "code"],
        "description": "Document parsing and code extraction",
    },
}


def get_available_models() -> List[str]:
    """Get list of available model names"""
    return list(MODEL_REGISTRY.keys())


def get_model_info(model_name: str) -> Dict[str, Any]:
    """Get information about a specific model"""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {get_available_models()}")
    return MODEL_REGISTRY[model_name].copy()


def get_models_for_task(task: str) -> List[str]:
    """Get models that support a specific task"""
    return [
        name for name, info in MODEL_REGISTRY.items()
        if task.lower() in [t.lower() for t in info["tasks"]]
    ]


class VLMLoader:
    """
    Unified model loader with memory management.
    
    Supports:
    - Loading models with 4-bit quantization
    - Automatic model swapping to fit VRAM budget
    - Multiple models loaded simultaneously
    
    Example:
        loader = VLMLoader(max_vram_gb=12.0)
        
        # Load models
        florence = loader.load("florence2")
        moondream = loader.load("moondream3")
        
        # Use models
        detections = florence.detect(image, "person, car")
        answer = moondream.query(image, "What is in this image?")
        
        # Unload to free memory
        loader.unload("moondream3")
    """
    
    def __init__(
        self,
        max_vram_gb: float = 12.0,
        device: str = "cuda",
        use_4bit: bool = True,
        auto_unload: bool = True,
    ):
        """
        Initialize loader.
        
        Args:
            max_vram_gb: Maximum VRAM budget in GB
            device: Default device for models
            use_4bit: Use 4-bit quantization by default
            auto_unload: Automatically unload models to fit budget
        """
        self.max_vram_gb = max_vram_gb
        self.device = device
        self.use_4bit = use_4bit
        self.auto_unload = auto_unload
        
        self._loaded_models: Dict[str, Any] = {}
        self._vram_usage: Dict[str, float] = {}
    
    def get_current_vram_usage(self) -> float:
        """Get current VRAM usage from loaded models"""
        return sum(self._vram_usage.values())
    
    def get_available_vram(self) -> float:
        """Get available VRAM within budget"""
        return self.max_vram_gb - self.get_current_vram_usage()
    
    def load(
        self,
        model_name: str,
        use_4bit: Optional[bool] = None,
        device: Optional[str] = None,
        **kwargs
    ) -> Any:
        """
        Load a model by name.
        
        Args:
            model_name: Name of model from registry
            use_4bit: Override default 4-bit setting
            device: Override default device
            **kwargs: Additional arguments for model init
            
        Returns:
            Loaded model instance
        """
        if model_name in self._loaded_models:
            logger.info(f"Model {model_name} already loaded")
            return self._loaded_models[model_name]
        
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_name}. Available: {get_available_models()}")
        
        info = MODEL_REGISTRY[model_name]
        use_4bit = use_4bit if use_4bit is not None else self.use_4bit
        device = device or self.device
        
        # Calculate VRAM needed
        vram_needed = info["vram_4bit_gb"] if use_4bit else info["vram_gb"]
        
        # Check if we need to unload models
        if self.auto_unload and vram_needed > self.get_available_vram():
            self._free_vram(vram_needed)
        
        if vram_needed > self.get_available_vram():
            raise RuntimeError(
                f"Not enough VRAM to load {model_name}. "
                f"Needed: {vram_needed}GB, Available: {self.get_available_vram()}GB"
            )
        
        # Import and instantiate model
        logger.info(f"Loading {model_name} ({info['hf_id']})...")
        
        try:
            import importlib
            module = importlib.import_module(info["module"])
            model_class = getattr(module, info["class"])
            
            model = model_class(
                device=device,
                use_4bit=use_4bit,
                **kwargs
            )
            model.load()
            
            self._loaded_models[model_name] = model
            self._vram_usage[model_name] = vram_needed
            
            logger.info(f"Loaded {model_name}. VRAM usage: {self.get_current_vram_usage():.1f}GB")
            return model
            
        except ImportError as e:
            raise ImportError(
                f"Failed to import {model_name}. "
                f"Make sure the model file exists at {info['module']}: {e}"
            )
    
    def unload(self, model_name: str) -> None:
        """Unload a model to free VRAM"""
        if model_name not in self._loaded_models:
            return
        
        model = self._loaded_models.pop(model_name)
        vram = self._vram_usage.pop(model_name, 0)
        
        model.unload()
        del model
        gc.collect()
        
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass
        
        logger.info(f"Unloaded {model_name}. Freed {vram:.1f}GB VRAM")
    
    def unload_all(self) -> None:
        """Unload all models"""
        for model_name in list(self._loaded_models.keys()):
            self.unload(model_name)
    
    def _free_vram(self, needed_gb: float) -> None:
        """Free VRAM by unloading models (LRU strategy)"""
        # Simple LRU: unload in order of loading
        while self.get_available_vram() < needed_gb and self._loaded_models:
            oldest = list(self._loaded_models.keys())[0]
            logger.info(f"Auto-unloading {oldest} to free VRAM")
            self.unload(oldest)
    
    def get_loaded_models(self) -> List[str]:
        """Get list of currently loaded models"""
        return list(self._loaded_models.keys())
    
    def get(self, model_name: str) -> Optional[Any]:
        """Get a loaded model by name, or None if not loaded"""
        return self._loaded_models.get(model_name)
    
    def __getitem__(self, model_name: str) -> Any:
        """Get loaded model or raise error"""
        if model_name not in self._loaded_models:
            raise KeyError(f"Model {model_name} not loaded")
        return self._loaded_models[model_name]
    
    def __contains__(self, model_name: str) -> bool:
        return model_name in self._loaded_models
    
    def __repr__(self) -> str:
        loaded = ", ".join(self._loaded_models.keys()) or "none"
        return f"<VLMLoader loaded=[{loaded}] vram={self.get_current_vram_usage():.1f}/{self.max_vram_gb}GB>"


# Convenience function
def load_model(model_name: str, **kwargs) -> Any:
    """
    Quick load a single model.
    
    Args:
        model_name: Name of model to load
        **kwargs: Arguments passed to model init
        
    Returns:
        Loaded model instance
    """
    loader = VLMLoader()
    return loader.load(model_name, **kwargs)
