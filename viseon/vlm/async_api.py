"""
Async API Module

Provides asynchronous processing for VLM models:
- Async/await interface
- Concurrent request handling
- Priority queues
- Rate limiting
"""

import asyncio
import gc
import logging
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class RequestStatus(Enum):
    """Status of an async request"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Priority(Enum):
    """Request priority levels"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class AsyncRequest:
    """An async processing request"""
    id: str
    image: Union[Image.Image, str, np.ndarray]
    prompt: str
    task: str
    priority: Priority = Priority.NORMAL
    status: RequestStatus = RequestStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    callback: Optional[Callable] = None
    
    def __lt__(self, other: "AsyncRequest"):
        # Higher priority first, then earlier creation
        if self.priority.value != other.priority.value:
            return self.priority.value > other.priority.value
        return self.created_at < other.created_at


@dataclass
class AsyncResponse:
    """Response from async processing"""
    request_id: str
    status: RequestStatus
    result: Any = None
    error: Optional[str] = None
    processing_time: Optional[float] = None
    
    @property
    def success(self) -> bool:
        return self.status == RequestStatus.COMPLETED and self.error is None


class AsyncVLM:
    """
    Async interface for VLM models.
    
    Provides non-blocking API for:
    - Submitting requests
    - Polling for results
    - Concurrent processing
    
    Example:
        async_vlm = AsyncVLM(model)
        
        # Submit requests
        req_id = await async_vlm.submit(image, "Describe this")
        
        # Get result
        response = await async_vlm.get_result(req_id)
        print(response.result)
        
        # Or use callback
        await async_vlm.submit(image, prompt, callback=handle_result)
    """
    
    def __init__(
        self,
        model: Any,
        max_concurrent: int = 1,
        max_queue_size: int = 100,
        rate_limit: Optional[float] = None,  # Requests per second
    ):
        """
        Initialize async VLM.
        
        Args:
            model: VLM model instance
            max_concurrent: Max concurrent processing (usually 1 for GPU)
            max_queue_size: Maximum queue size
            rate_limit: Optional rate limit (requests/second)
        """
        self.model = model
        self.max_concurrent = max_concurrent
        self.max_queue_size = max_queue_size
        self.rate_limit = rate_limit
        
        self._queue: asyncio.PriorityQueue = None
        self._results: Dict[str, AsyncRequest] = {}
        self._processing: int = 0
        self._running: bool = False
        self._executor = ThreadPoolExecutor(max_workers=max_concurrent)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._last_request_time: float = 0
    
    async def start(self):
        """Start the async processor"""
        if self._running:
            return
        
        self._running = True
        self._loop = asyncio.get_event_loop()
        self._queue = asyncio.PriorityQueue(maxsize=self.max_queue_size)
        self._worker_task = asyncio.create_task(self._worker_loop())
        
        # Ensure model is loaded
        if hasattr(self.model, 'load'):
            await self._loop.run_in_executor(self._executor, self.model.load)
        
        logger.info("AsyncVLM started")
    
    async def stop(self):
        """Stop the async processor"""
        self._running = False
        
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        
        self._executor.shutdown(wait=True)
        logger.info("AsyncVLM stopped")
    
    async def submit(
        self,
        image: Union[Image.Image, str, np.ndarray],
        prompt: str = "",
        task: str = "query",
        priority: Priority = Priority.NORMAL,
        callback: Optional[Callable[[AsyncResponse], None]] = None,
        metadata: Optional[Dict] = None,
    ) -> str:
        """
        Submit a request for processing.
        
        Args:
            image: Input image
            prompt: Query/prompt
            task: Task type
            priority: Request priority
            callback: Optional callback for result
            metadata: Optional metadata
            
        Returns:
            Request ID
        """
        if not self._running:
            await self.start()
        
        request_id = str(uuid.uuid4())[:8]
        
        request = AsyncRequest(
            id=request_id,
            image=image,
            prompt=prompt,
            task=task,
            priority=priority,
            callback=callback,
            metadata=metadata or {},
        )
        
        self._results[request_id] = request
        await self._queue.put(request)
        
        logger.debug(f"Submitted request {request_id}")
        return request_id
    
    async def get_result(
        self,
        request_id: str,
        timeout: Optional[float] = None,
    ) -> AsyncResponse:
        """
        Get result for a request (waits if not ready).
        
        Args:
            request_id: Request ID
            timeout: Optional timeout in seconds
            
        Returns:
            AsyncResponse
        """
        if request_id not in self._results:
            return AsyncResponse(
                request_id=request_id,
                status=RequestStatus.FAILED,
                error="Request not found",
            )
        
        request = self._results[request_id]
        
        start = time.time()
        while request.status in [RequestStatus.PENDING, RequestStatus.PROCESSING]:
            if timeout and (time.time() - start) > timeout:
                return AsyncResponse(
                    request_id=request_id,
                    status=RequestStatus.PENDING,
                    error="Timeout",
                )
            await asyncio.sleep(0.1)
            request = self._results[request_id]
        
        processing_time = None
        if request.started_at and request.completed_at:
            processing_time = request.completed_at - request.started_at
        
        return AsyncResponse(
            request_id=request_id,
            status=request.status,
            result=request.result,
            error=request.error,
            processing_time=processing_time,
        )
    
    async def get_status(self, request_id: str) -> RequestStatus:
        """Get status of a request"""
        if request_id not in self._results:
            return RequestStatus.FAILED
        return self._results[request_id].status
    
    async def cancel(self, request_id: str) -> bool:
        """Cancel a pending request"""
        if request_id not in self._results:
            return False
        
        request = self._results[request_id]
        if request.status == RequestStatus.PENDING:
            request.status = RequestStatus.CANCELLED
            return True
        return False
    
    def get_queue_size(self) -> int:
        """Get current queue size"""
        return self._queue.qsize() if self._queue else 0
    
    async def _worker_loop(self):
        """Main worker loop"""
        while self._running:
            try:
                # Rate limiting
                if self.rate_limit:
                    elapsed = time.time() - self._last_request_time
                    min_interval = 1.0 / self.rate_limit
                    if elapsed < min_interval:
                        await asyncio.sleep(min_interval - elapsed)
                
                # Get next request
                try:
                    request = await asyncio.wait_for(
                        self._queue.get(),
                        timeout=1.0
                    )
                except asyncio.TimeoutError:
                    continue
                
                # Skip cancelled
                if request.status == RequestStatus.CANCELLED:
                    continue
                
                # Process
                request.status = RequestStatus.PROCESSING
                request.started_at = time.time()
                self._processing += 1
                
                try:
                    result = await self._process_request(request)
                    request.result = result
                    request.status = RequestStatus.COMPLETED
                except Exception as e:
                    logger.error(f"Request {request.id} failed: {e}")
                    request.error = str(e)
                    request.status = RequestStatus.FAILED
                finally:
                    request.completed_at = time.time()
                    self._processing -= 1
                    self._last_request_time = time.time()
                
                # Callback
                if request.callback:
                    try:
                        response = AsyncResponse(
                            request_id=request.id,
                            status=request.status,
                            result=request.result,
                            error=request.error,
                            processing_time=request.completed_at - request.started_at,
                        )
                        request.callback(response)
                    except Exception as e:
                        logger.error(f"Callback error: {e}")
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Worker error: {e}")
                await asyncio.sleep(1)
    
    async def _process_request(self, request: AsyncRequest) -> Any:
        """Process a single request"""
        
        # Load image
        image = request.image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Run in executor (model operations are blocking)
        def run_model():
            if request.task == "query" and hasattr(self.model, 'query'):
                result = self.model.query(image, request.prompt)
                return result.answer or result.text
            elif request.task == "caption" and hasattr(self.model, 'caption'):
                result = self.model.caption(image)
                return result.caption or result.text
            elif request.task == "detect" and hasattr(self.model, 'detect'):
                result = self.model.detect(image, request.prompt)
                return result.boxes
            elif request.task == "ocr" and hasattr(self.model, 'ocr'):
                result = self.model.ocr(image)
                return result.text
            else:
                result = self.model(image, request.prompt, task=request.task)
                return result
        
        return await self._loop.run_in_executor(self._executor, run_model)


class AsyncPool:
    """
    Pool of async VLM instances for load balancing.
    
    Example:
        pool = AsyncPool([model1, model2], strategy="round_robin")
        
        # Requests are distributed
        await pool.submit(image1, prompt)
        await pool.submit(image2, prompt)
    """
    
    def __init__(
        self,
        models: List[Any],
        strategy: str = "round_robin",  # or "least_busy"
    ):
        self.instances = [AsyncVLM(m) for m in models]
        self.strategy = strategy
        self._current = 0
    
    async def start(self):
        """Start all instances"""
        for instance in self.instances:
            await instance.start()
    
    async def stop(self):
        """Stop all instances"""
        for instance in self.instances:
            await instance.stop()
    
    async def submit(self, *args, **kwargs) -> str:
        """Submit to selected instance"""
        instance = self._select_instance()
        return await instance.submit(*args, **kwargs)
    
    def _select_instance(self) -> AsyncVLM:
        """Select instance based on strategy"""
        if self.strategy == "round_robin":
            instance = self.instances[self._current]
            self._current = (self._current + 1) % len(self.instances)
            return instance
        elif self.strategy == "least_busy":
            return min(self.instances, key=lambda x: x.get_queue_size())
        else:
            return self.instances[0]


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

async def async_process(
    model: Any,
    images: List[Union[str, Image.Image]],
    prompt: str = "",
    task: str = "query",
    max_concurrent: int = 1,
) -> List[AsyncResponse]:
    """
    Process images asynchronously.
    
    Example:
        responses = await async_process(model, images, "Describe")
        for r in responses:
            print(r.result)
    """
    async_vlm = AsyncVLM(model, max_concurrent=max_concurrent)
    await async_vlm.start()
    
    try:
        # Submit all
        request_ids = []
        for img in images:
            req_id = await async_vlm.submit(img, prompt, task)
            request_ids.append(req_id)
        
        # Collect results
        responses = []
        for req_id in request_ids:
            response = await async_vlm.get_result(req_id)
            responses.append(response)
        
        return responses
    finally:
        await async_vlm.stop()


def run_async(coro):
    """Run async function synchronously"""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    return loop.run_until_complete(coro)
