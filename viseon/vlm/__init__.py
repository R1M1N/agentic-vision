"""
viseon.vlm - Vision Language Model Integration Module

This module provides unified interfaces to multiple VLM models for:
- Zero-shot detection and grounding (Florence-2)
- Visual QA, captioning, and object localization (Moondream3)
- OCR and document understanding (HunyuanOCR, dots.ocr)
- GUI agents and computer use (Fara-7B, UI-TARS)
- Physical AI reasoning (Cosmos-Reason2)

All models support 4-bit quantization for efficient GPU usage.
"""

from .base import VLMBase, VLMOutput
from .loader import VLMLoader, get_available_models, load_model

# Streaming and caching
from .streaming import (
    VideoStream,
    StreamFrame,
    StreamResult,
    ConversationSession,
    StreamProcessor,
    stream_video,
    stream_camera,
    create_chat_session,
)

from .cache import (
    ModelCache,
    SmartModelSwapper,
    get_model_cache,
    get_smart_swapper,
    clear_model_cache,
)

# Production features
from .batch import (
    BatchProcessor,
    DynamicBatcher,
    BatchItem,
    BatchResult,
    BatchStats,
    batch_process,
    batch_process_folder,
)

from .async_api import (
    AsyncVLM,
    AsyncRequest,
    AsyncResponse,
    AsyncPool,
    Priority,
    async_process,
    run_async,
)

from .versioning import (
    ModelRegistry,
    ModelVersion,
    ModelStage,
    get_registry,
    register_model,
)

from .ab_testing import (
    ABTest,
    Variant,
    ExperimentConfig,
    create_experiment,
)

# Fine-tuning and RAG
from .finetuning import (
    VLMDataset,
    VLMTrainer,
    TrainingConfig,
    TrainingExample,
    create_trainer,
    quick_finetune,
)

from .rag import (
    ImageRAG,
    ImageEncoder,
    VectorIndex,
    ImageDocument,
    SearchResult,
    create_image_rag,
    search_images,
    index_folder,
)

# Lazy imports for model classes
_model_classes = {}

def __getattr__(name):
    """Lazy loading of model classes"""
    if name in _model_classes:
        return _model_classes[name]
    
    if name == "Florence2":
        from .models.florence2 import Florence2
        _model_classes[name] = Florence2
        return Florence2
    elif name == "Moondream3":
        from .models.moondream3 import Moondream3
        _model_classes[name] = Moondream3
        return Moondream3
    elif name == "HunyuanOCR":
        from .models.hunyuan_ocr import HunyuanOCR
        _model_classes[name] = HunyuanOCR
        return HunyuanOCR
    elif name == "DotsOCR":
        from .models.dots_ocr import DotsOCR
        _model_classes[name] = DotsOCR
        return DotsOCR
    elif name == "QwenVL":
        from .models.qwen_vl import QwenVL
        _model_classes[name] = QwenVL
        return QwenVL
    elif name == "Fara":
        from .models.fara import Fara
        _model_classes[name] = Fara
        return Fara
    elif name == "UITARS":
        from .models.ui_tars import UITARS
        _model_classes[name] = UITARS
        return UITARS
    elif name == "CosmosReason":
        from .models.cosmos_reason import CosmosReason
        _model_classes[name] = CosmosReason
        return CosmosReason
    elif name == "VLMServer":
        from .server import VLMServer
        _model_classes[name] = VLMServer
        return VLMServer
    
    raise AttributeError(f"module 'viseon.vlm' has no attribute '{name}'")

__all__ = [
    # Core
    "VLMBase",
    "VLMOutput", 
    "VLMLoader",
    "get_available_models",
    "load_model",
    
    # Streaming
    "VideoStream",
    "StreamFrame",
    "StreamResult",
    "ConversationSession",
    "StreamProcessor",
    "stream_video",
    "stream_camera",
    "create_chat_session",
    
    # Caching
    "ModelCache",
    "SmartModelSwapper",
    "get_model_cache",
    "get_smart_swapper",
    "clear_model_cache",
    
    # Batch
    "BatchProcessor",
    "DynamicBatcher",
    "BatchItem",
    "BatchResult",
    "BatchStats",
    "batch_process",
    "batch_process_folder",
    
    # Async
    "AsyncVLM",
    "AsyncRequest",
    "AsyncResponse",
    "AsyncPool",
    "Priority",
    "async_process",
    "run_async",
    
    # Versioning
    "ModelRegistry",
    "ModelVersion",
    "ModelStage",
    "get_registry",
    "register_model",
    
    # A/B Testing
    "ABTest",
    "Variant",
    "ExperimentConfig",
    "create_experiment",
    
    # Fine-tuning
    "VLMDataset",
    "VLMTrainer",
    "TrainingConfig",
    "TrainingExample",
    "create_trainer",
    "quick_finetune",
    
    # RAG
    "ImageRAG",
    "ImageEncoder",
    "VectorIndex",
    "ImageDocument",
    "SearchResult",
    "create_image_rag",
    "search_images",
    "index_folder",
    
    # Server
    "VLMServer",
    
    # Model classes (lazy loaded)
    "Florence2",
    "Moondream3",
    "HunyuanOCR",
    "DotsOCR",
    "QwenVL",
    "Fara",
    "UITARS",
    "CosmosReason",
]



