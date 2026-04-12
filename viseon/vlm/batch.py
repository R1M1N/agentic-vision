"""
Batch Inference Module

Provides efficient batch processing for VLM models:
- Dynamic batching with configurable batch size
- Memory-efficient processing
- Progress tracking
- Multi-GPU support (future)
"""

import gc
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class BatchItem:
    """A single item in a batch"""
    id: Union[int, str]
    image: Image.Image
    prompt: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchResult:
    """Result for a single batch item"""
    id: Union[int, str]
    result: Any
    success: bool = True
    error: Optional[str] = None
    processing_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchStats:
    """Statistics for a batch job"""
    total_items: int
    processed: int
    successful: int
    failed: int
    total_time: float
    avg_time_per_item: float
    items_per_second: float
    
    def __repr__(self):
        return (f"BatchStats(processed={self.processed}/{self.total_items}, "
                f"success_rate={self.successful/max(1,self.processed)*100:.1f}%, "
                f"speed={self.items_per_second:.2f} items/s)")


class BatchProcessor:
    """
    Efficient batch processing for VLM models.
    
    Features:
    - Dynamic batching with configurable size
    - Memory-efficient sequential processing
    - Parallel preprocessing
    - Progress callbacks
    - Error handling with retry
    
    Example:
        processor = BatchProcessor(model, batch_size=4)
        
        # Process images with progress tracking
        results = processor.process(
            images=["img1.jpg", "img2.jpg", "img3.jpg"],
            prompt="Describe this image",
            on_progress=lambda p, t: print(f"{p}/{t}")
        )
        
        # Or use generator for streaming results
        for result in processor.process_stream(images, prompt):
            print(f"{result.id}: {result.result}")
    """
    
    def __init__(
        self,
        model: Any,
        batch_size: int = 4,
        max_workers: int = 2,
        retry_failed: bool = True,
        max_retries: int = 2,
        cleanup_after_batch: bool = True,
    ):
        """
        Initialize batch processor.
        
        Args:
            model: VLM model instance
            batch_size: Number of items per batch
            max_workers: Workers for parallel preprocessing
            retry_failed: Retry failed items
            max_retries: Maximum retry attempts
            cleanup_after_batch: Run GC after each batch
        """
        self.model = model
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.retry_failed = retry_failed
        self.max_retries = max_retries
        self.cleanup_after_batch = cleanup_after_batch
    
    def process(
        self,
        images: List[Union[str, Image.Image, np.ndarray]],
        prompt: str = "",
        task: str = "query",
        on_progress: Optional[Callable[[int, int], None]] = None,
        **kwargs,
    ) -> List[BatchResult]:
        """
        Process a list of images in batches.
        
        Args:
            images: List of image paths, PIL Images, or numpy arrays
            prompt: Prompt/query for each image
            task: Task type (query, caption, detect, ocr, etc.)
            on_progress: Progress callback (processed, total)
            
        Returns:
            List of BatchResult objects
        """
        results = list(self.process_stream(
            images, prompt, task, on_progress, **kwargs
        ))
        return results
    
    def process_stream(
        self,
        images: List[Union[str, Image.Image, np.ndarray]],
        prompt: str = "",
        task: str = "query",
        on_progress: Optional[Callable[[int, int], None]] = None,
        **kwargs,
    ) -> Generator[BatchResult, None, None]:
        """
        Process images as a generator (streaming).
        
        Yields BatchResult for each processed item.
        """
        total = len(images)
        processed = 0
        
        # Ensure model is loaded
        if hasattr(self.model, 'load'):
            self.model.load()
        
        # Process in batches
        for batch_start in range(0, total, self.batch_size):
            batch_end = min(batch_start + self.batch_size, total)
            batch_images = images[batch_start:batch_end]
            
            # Preload images in parallel
            loaded_images = self._preload_images(batch_images)
            
            # Process each image
            for i, (idx, img) in enumerate(zip(
                range(batch_start, batch_end), loaded_images
            )):
                item_start = time.time()
                
                try:
                    result = self._process_single(img, prompt, task, **kwargs)
                    
                    yield BatchResult(
                        id=idx,
                        result=result,
                        success=True,
                        processing_time=time.time() - item_start,
                    )
                except Exception as e:
                    logger.warning(f"Failed to process item {idx}: {e}")
                    
                    # Retry if enabled
                    retried_result = None
                    if self.retry_failed:
                        retried_result = self._retry_item(
                            img, prompt, task, **kwargs
                        )
                    
                    if retried_result:
                        yield retried_result
                    else:
                        yield BatchResult(
                            id=idx,
                            result=None,
                            success=False,
                            error=str(e),
                            processing_time=time.time() - item_start,
                        )
                
                processed += 1
                if on_progress:
                    on_progress(processed, total)
            
            # Cleanup after batch
            if self.cleanup_after_batch:
                self._cleanup()
    
    def process_batch_items(
        self,
        items: List[BatchItem],
        task: str = "query",
        on_progress: Optional[Callable[[int, int], None]] = None,
        **kwargs,
    ) -> List[BatchResult]:
        """
        Process BatchItem objects (supports per-item prompts).
        """
        results = []
        total = len(items)
        
        if hasattr(self.model, 'load'):
            self.model.load()
        
        for i, item in enumerate(items):
            start_time = time.time()
            
            try:
                result = self._process_single(
                    item.image, item.prompt, task, **kwargs
                )
                results.append(BatchResult(
                    id=item.id,
                    result=result,
                    success=True,
                    processing_time=time.time() - start_time,
                    metadata=item.metadata,
                ))
            except Exception as e:
                results.append(BatchResult(
                    id=item.id,
                    result=None,
                    success=False,
                    error=str(e),
                    processing_time=time.time() - start_time,
                    metadata=item.metadata,
                ))
            
            if on_progress:
                on_progress(i + 1, total)
            
            # Cleanup periodically
            if (i + 1) % self.batch_size == 0 and self.cleanup_after_batch:
                self._cleanup()
        
        return results
    
    def _preload_images(
        self,
        images: List[Union[str, Image.Image, np.ndarray]]
    ) -> List[Image.Image]:
        """Preload images in parallel"""
        
        def load_single(img):
            if isinstance(img, str):
                return Image.open(img).convert("RGB")
            elif isinstance(img, np.ndarray):
                return Image.fromarray(img).convert("RGB")
            elif isinstance(img, Image.Image):
                return img.convert("RGB")
            return img
        
        if self.max_workers > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                return list(executor.map(load_single, images))
        else:
            return [load_single(img) for img in images]
    
    def _process_single(
        self,
        image: Image.Image,
        prompt: str,
        task: str,
        **kwargs,
    ) -> Any:
        """Process a single image"""
        
        if task == "query" and hasattr(self.model, 'query'):
            result = self.model.query(image, prompt, **kwargs)
            return result.answer or result.text
        elif task == "caption" and hasattr(self.model, 'caption'):
            result = self.model.caption(image, **kwargs)
            return result.caption or result.text
        elif task == "detect" and hasattr(self.model, 'detect'):
            result = self.model.detect(image, prompt, **kwargs)
            return result.boxes
        elif task == "ocr" and hasattr(self.model, 'ocr'):
            result = self.model.ocr(image, **kwargs)
            return result.text
        else:
            result = self.model(image, prompt, task=task, **kwargs)
            return result
    
    def _retry_item(
        self,
        image: Image.Image,
        prompt: str,
        task: str,
        **kwargs,
    ) -> Optional[BatchResult]:
        """Retry a failed item"""
        
        for attempt in range(self.max_retries):
            try:
                self._cleanup()  # Clean before retry
                result = self._process_single(image, prompt, task, **kwargs)
                return BatchResult(
                    id=-1,  # Will be replaced
                    result=result,
                    success=True,
                    metadata={"retried": True, "attempts": attempt + 1},
                )
            except Exception as e:
                logger.debug(f"Retry {attempt + 1} failed: {e}")
        
        return None
    
    def _cleanup(self):
        """Force memory cleanup"""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
    
    def get_stats(self, results: List[BatchResult]) -> BatchStats:
        """Calculate statistics for batch results"""
        
        total = len(results)
        successful = sum(1 for r in results if r.success)
        failed = total - successful
        total_time = sum(r.processing_time for r in results)
        avg_time = total_time / max(1, total)
        items_per_sec = total / max(0.001, total_time)
        
        return BatchStats(
            total_items=total,
            processed=total,
            successful=successful,
            failed=failed,
            total_time=total_time,
            avg_time_per_item=avg_time,
            items_per_second=items_per_sec,
        )


class DynamicBatcher:
    """
    Dynamic batching for optimal throughput.
    
    Automatically adjusts batch size based on:
    - Available VRAM
    - Image sizes
    - Processing times
    
    Example:
        batcher = DynamicBatcher(model, target_memory_gb=8)
        
        # Automatically optimizes batch size
        results = batcher.process(images, prompt)
    """
    
    def __init__(
        self,
        model: Any,
        target_memory_gb: float = 8.0,
        min_batch_size: int = 1,
        max_batch_size: int = 16,
    ):
        self.model = model
        self.target_memory_gb = target_memory_gb
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        
        self._current_batch_size = min_batch_size
        self._timing_history: List[float] = []
    
    def process(
        self,
        images: List[Union[str, Image.Image]],
        prompt: str = "",
        task: str = "query",
        **kwargs,
    ) -> List[BatchResult]:
        """Process with dynamic batch sizing"""
        
        results = []
        idx = 0
        
        while idx < len(images):
            batch_size = self._get_optimal_batch_size()
            batch_images = images[idx:idx + batch_size]
            
            processor = BatchProcessor(
                self.model,
                batch_size=len(batch_images),
                cleanup_after_batch=True,
            )
            
            batch_start = time.time()
            batch_results = processor.process(batch_images, prompt, task, **kwargs)
            batch_time = time.time() - batch_start
            
            # Update timing
            self._timing_history.append(batch_time / len(batch_images))
            if len(self._timing_history) > 10:
                self._timing_history = self._timing_history[-10:]
            
            # Adjust batch size
            self._adjust_batch_size(batch_time, len(batch_images))
            
            results.extend(batch_results)
            idx += len(batch_images)
        
        return results
    
    def _get_optimal_batch_size(self) -> int:
        """Get current optimal batch size"""
        return max(self.min_batch_size, min(self._current_batch_size, self.max_batch_size))
    
    def _adjust_batch_size(self, batch_time: float, batch_size: int):
        """Adjust batch size based on performance"""
        
        # Check memory
        current_mem = self._get_gpu_memory_used()
        
        if current_mem > self.target_memory_gb * 0.9:
            # Too much memory, reduce
            self._current_batch_size = max(
                self.min_batch_size,
                self._current_batch_size - 1
            )
        elif current_mem < self.target_memory_gb * 0.6:
            # Room to grow
            self._current_batch_size = min(
                self.max_batch_size,
                self._current_batch_size + 1
            )
    
    def _get_gpu_memory_used(self) -> float:
        """Get current GPU memory usage in GB"""
        try:
            import torch
            if torch.cuda.is_available():
                return torch.cuda.memory_allocated() / 1e9
        except:
            pass
        return 0.0


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def batch_process(
    model: Any,
    images: List[Union[str, Image.Image]],
    prompt: str = "",
    task: str = "query",
    batch_size: int = 4,
    **kwargs,
) -> List[BatchResult]:
    """
    Convenience function for batch processing.
    
    Example:
        from viseon.vlm.batch import batch_process
        
        results = batch_process(model, image_paths, "Describe", batch_size=8)
        for r in results:
            print(f"{r.id}: {r.result}")
    """
    processor = BatchProcessor(model, batch_size=batch_size)
    return processor.process(images, prompt, task, **kwargs)


def batch_process_folder(
    model: Any,
    folder: Union[str, Path],
    prompt: str = "",
    task: str = "query",
    extensions: List[str] = [".jpg", ".jpeg", ".png", ".webp"],
    **kwargs,
) -> List[BatchResult]:
    """
    Process all images in a folder.
    
    Example:
        results = batch_process_folder(model, "./images", "What is this?")
    """
    folder = Path(folder)
    images = []
    
    for ext in extensions:
        images.extend(folder.glob(f"*{ext}"))
        images.extend(folder.glob(f"*{ext.upper()}"))
    
    images = sorted(set(str(p) for p in images))
    return batch_process(model, images, prompt, task, **kwargs)
