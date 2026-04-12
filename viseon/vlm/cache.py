"""
Model Caching System

Provides intelligent model caching with:
- LRU (Least Recently Used) eviction
- VRAM budget management
- Disk-based model cache
- Automatic model swapping
"""

import gc
import hashlib
import json
import logging
import os
import shutil
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

logger = logging.getLogger(__name__)

# Default cache directory
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "viseon" / "models"


@dataclass
class CachedModel:
    """Metadata for a cached model"""
    name: str
    model_id: str
    class_name: str
    module_path: str
    vram_gb: float
    last_used: float = field(default_factory=time.time)
    use_count: int = 0
    cached_on_disk: bool = False
    disk_path: Optional[str] = None
    
    def touch(self):
        """Update last used time"""
        self.last_used = time.time()
        self.use_count += 1


class ModelCache:
    """
    LRU Model Cache with VRAM management.
    
    Features:
    - Keeps frequently used models in memory
    - Automatically evicts least recently used models
    - Respects VRAM budget
    - Optional disk-based persistence
    
    Example:
        cache = ModelCache(max_vram_gb=10.0, max_models=3)
        
        # Load model (cached if already loaded)
        model = cache.get_or_load("florence2")
        
        # Use model...
        
        # Model stays in cache until evicted
    """
    
    def __init__(
        self,
        max_vram_gb: float = 12.0,
        max_models: int = 5,
        cache_dir: Optional[Path] = None,
        enable_disk_cache: bool = True,
    ):
        """
        Initialize model cache.
        
        Args:
            max_vram_gb: Maximum VRAM budget in GB
            max_models: Maximum models to keep in memory
            cache_dir: Directory for disk cache
            enable_disk_cache: Enable disk-based caching
        """
        self.max_vram_gb = max_vram_gb
        self.max_models = max_models
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.enable_disk_cache = enable_disk_cache
        
        # LRU cache: OrderedDict maintains insertion order
        self._models: OrderedDict[str, Any] = OrderedDict()
        self._metadata: Dict[str, CachedModel] = {}
        self._current_vram: float = 0.0
        
        # Create cache directory
        if enable_disk_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def get_or_load(
        self,
        name: str,
        loader_func: Optional[callable] = None,
        vram_gb: Optional[float] = None,
        **kwargs,
    ) -> Any:
        """
        Get model from cache or load it.
        
        Args:
            name: Model name
            loader_func: Function to load model if not cached
            vram_gb: VRAM requirement (for eviction)
            
        Returns:
            Loaded model instance
        """
        # Check if already in memory
        if name in self._models:
            # Move to end (most recently used)
            self._models.move_to_end(name)
            self._metadata[name].touch()
            logger.debug(f"Cache hit: {name}")
            return self._models[name]
        
        # Need to load
        if loader_func is None:
            # Try to load from VLM loader
            from .loader import VLMLoader
            loader = VLMLoader(max_vram_gb=self.max_vram_gb)
            model = loader.load(name, **kwargs)
            vram_gb = loader.MODEL_REGISTRY.get(name, {}).get("vram_4bit_gb", 4.0)
        else:
            model = loader_func(**kwargs)
            vram_gb = vram_gb or 4.0
        
        # Evict if needed
        self._evict_if_needed(vram_gb)
        
        # Add to cache
        self._models[name] = model
        self._metadata[name] = CachedModel(
            name=name,
            model_id=getattr(model, 'HF_MODEL_ID', name),
            class_name=model.__class__.__name__,
            module_path=model.__class__.__module__,
            vram_gb=vram_gb,
        )
        self._current_vram += vram_gb
        
        logger.info(f"Loaded model: {name} ({vram_gb}GB VRAM)")
        return model
    
    def unload(self, name: str, save_to_disk: bool = False):
        """
        Unload model from memory.
        
        Args:
            name: Model name
            save_to_disk: Save state to disk before unloading
        """
        if name not in self._models:
            return
        
        model = self._models.pop(name)
        metadata = self._metadata.get(name)
        
        # Save to disk if requested
        if save_to_disk and self.enable_disk_cache and metadata:
            self._save_to_disk(name, model, metadata)
        
        # Unload model
        if hasattr(model, 'unload'):
            model.unload()
        del model
        
        # Update VRAM tracking
        if metadata:
            self._current_vram -= metadata.vram_gb
        
        self._force_cleanup()
        logger.info(f"Unloaded model: {name}")
    
    def unload_all(self, save_to_disk: bool = False):
        """Unload all models"""
        for name in list(self._models.keys()):
            self.unload(name, save_to_disk=save_to_disk)
    
    def swap(self, new_model: str, **kwargs) -> Any:
        """
        Swap to a different model, evicting others if needed.
        
        Args:
            new_model: Name of model to load
            
        Returns:
            Loaded model
        """
        return self.get_or_load(new_model, **kwargs)
    
    def preload(self, models: List[str], **kwargs):
        """
        Preload multiple models into cache.
        
        Will evict as needed to fit within budget.
        """
        for name in models:
            try:
                self.get_or_load(name, **kwargs)
            except Exception as e:
                logger.warning(f"Failed to preload {name}: {e}")
    
    def _evict_if_needed(self, required_vram: float):
        """Evict models to make room for new one"""
        
        # Check model count
        while len(self._models) >= self.max_models:
            self._evict_lru()
        
        # Check VRAM
        while self._current_vram + required_vram > self.max_vram_gb:
            if not self._models:
                break  # No more models to evict
            self._evict_lru()
    
    def _evict_lru(self):
        """Evict least recently used model"""
        if not self._models:
            return
        
        # Get oldest (first) item
        name = next(iter(self._models))
        logger.info(f"Evicting LRU model: {name}")
        self.unload(name, save_to_disk=self.enable_disk_cache)
    
    def _save_to_disk(self, name: str, model: Any, metadata: CachedModel):
        """Save model state to disk cache"""
        try:
            model_dir = self.cache_dir / name
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Save metadata
            meta_path = model_dir / "metadata.json"
            with open(meta_path, 'w') as f:
                json.dump({
                    "name": metadata.name,
                    "model_id": metadata.model_id,
                    "class_name": metadata.class_name,
                    "module_path": metadata.module_path,
                    "vram_gb": metadata.vram_gb,
                    "use_count": metadata.use_count,
                }, f)
            
            metadata.cached_on_disk = True
            metadata.disk_path = str(model_dir)
            
            logger.debug(f"Model metadata saved to disk: {name}")
        except Exception as e:
            logger.warning(f"Failed to save model to disk: {e}")
    
    def _force_cleanup(self):
        """Force garbage collection and VRAM cleanup"""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except:
            pass
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "models_loaded": len(self._models),
            "max_models": self.max_models,
            "vram_used_gb": self._current_vram,
            "max_vram_gb": self.max_vram_gb,
            "models": {
                name: {
                    "vram_gb": meta.vram_gb,
                    "use_count": meta.use_count,
                    "last_used": meta.last_used,
                }
                for name, meta in self._metadata.items()
            }
        }
    
    def __contains__(self, name: str) -> bool:
        return name in self._models
    
    def __len__(self) -> int:
        return len(self._models)


class SmartModelSwapper:
    """
    Intelligent model swapping based on task requirements.
    
    Automatically selects and loads the best model for each task,
    managing VRAM efficiently.
    
    Example:
        swapper = SmartModelSwapper(max_vram_gb=10)
        
        # Automatically selects best model for task
        result = swapper.run_task("ocr", image)
        result = swapper.run_task("detect", image, prompt="person")
    """
    
    # Task to model mapping (priority order)
    TASK_MODELS = {
        "ocr": ["hunyuan_ocr", "dots_ocr", "qwen_vl"],
        "detect": ["florence2", "moondream3"],
        "caption": ["moondream3", "florence2", "qwen_vl"],
        "query": ["moondream3", "qwen_vl", "minicpm_v"],
        "vqa": ["moondream3", "qwen_vl"],
        "reasoning": ["qwen3_vl_thinking", "cosmos_reason"],
        "gui": ["fara", "ui_tars"],
        "table": ["hunyuan_ocr", "dolphin_v2"],
        "formula": ["hunyuan_ocr", "dots_ocr"],
        "classify": ["clip", "moondream3"],
        "embed": ["clip"],
        "robotics": ["dream_vla", "cosmos_reason"],
    }
    
    def __init__(
        self,
        max_vram_gb: float = 12.0,
        preferred_models: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize smart swapper.
        
        Args:
            max_vram_gb: VRAM budget
            preferred_models: Override default task-model mapping
        """
        self.cache = ModelCache(max_vram_gb=max_vram_gb, max_models=2)
        self.preferred_models = preferred_models or {}
        self._current_model: Optional[str] = None
    
    def get_model_for_task(self, task: str) -> str:
        """Get best model for a task"""
        if task in self.preferred_models:
            return self.preferred_models[task]
        
        models = self.TASK_MODELS.get(task, ["moondream3"])
        return models[0]  # Return highest priority
    
    def run_task(
        self,
        task: str,
        image: Any,
        prompt: str = "",
        **kwargs,
    ) -> Any:
        """
        Run a task with automatic model selection.
        
        Args:
            task: Task type (ocr, detect, caption, etc.)
            image: Input image
            prompt: Optional prompt
            
        Returns:
            Task result
        """
        model_name = self.get_model_for_task(task)
        
        # Load model (from cache or fresh)
        model = self.cache.get_or_load(model_name)
        self._current_model = model_name
        
        # Ensure model is loaded
        if hasattr(model, 'load'):
            model.load()
        
        # Run task
        if task == "ocr" and hasattr(model, 'ocr'):
            return model.ocr(image, **kwargs)
        elif task == "detect" and hasattr(model, 'detect'):
            return model.detect(image, prompt, **kwargs)
        elif task == "caption" and hasattr(model, 'caption'):
            return model.caption(image, **kwargs)
        elif task in ["query", "vqa"] and hasattr(model, 'query'):
            return model.query(image, prompt, **kwargs)
        elif task == "reasoning" and hasattr(model, 'query'):
            return model.query(image, prompt, reasoning=True, **kwargs)
        elif task == "gui" and hasattr(model, 'act'):
            return model.act(image, prompt, **kwargs)
        elif task == "classify" and hasattr(model, 'classify'):
            categories = kwargs.pop("categories", [])
            return model.classify(image, categories, **kwargs)
        else:
            # Generic call
            return model(image, prompt, task=task, **kwargs)
    
    def unload_current(self):
        """Unload current model"""
        if self._current_model:
            self.cache.unload(self._current_model)
            self._current_model = None
    
    def unload_all(self):
        """Unload all cached models"""
        self.cache.unload_all()
        self._current_model = None
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        stats = self.cache.get_stats()
        stats["current_model"] = self._current_model
        return stats


# =============================================================================
# GLOBAL CACHE INSTANCE
# =============================================================================

_global_cache: Optional[ModelCache] = None
_global_swapper: Optional[SmartModelSwapper] = None


def get_model_cache(max_vram_gb: float = 12.0) -> ModelCache:
    """Get or create global model cache"""
    global _global_cache
    if _global_cache is None:
        _global_cache = ModelCache(max_vram_gb=max_vram_gb)
    return _global_cache


def get_smart_swapper(max_vram_gb: float = 12.0) -> SmartModelSwapper:
    """Get or create global smart swapper"""
    global _global_swapper
    if _global_swapper is None:
        _global_swapper = SmartModelSwapper(max_vram_gb=max_vram_gb)
    return _global_swapper


def clear_model_cache():
    """Clear all cached models"""
    global _global_cache, _global_swapper
    
    if _global_cache:
        _global_cache.unload_all()
    if _global_swapper:
        _global_swapper.unload_all()
    
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except:
        pass
