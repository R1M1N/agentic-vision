"""
Streaming Inference Module

Provides streaming inference for:
- Video processing (frame-by-frame with generator interface)
- Chat/conversation mode with context
- Real-time camera/screen capture
"""

import gc
import logging
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from queue import Queue, Empty
from typing import Any, Callable, Dict, Generator, Iterator, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class StreamFrame:
    """A single frame from a video/image stream"""
    image: Image.Image
    frame_id: int
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamResult:
    """Result from processing a stream frame"""
    frame_id: int
    timestamp: float
    result: Any
    processing_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationTurn:
    """A single turn in a conversation"""
    role: str  # "user" or "assistant"
    content: str
    image: Optional[Image.Image] = None
    timestamp: float = field(default_factory=time.time)


class VideoStream:
    """
    Streaming video inference with frame-by-frame processing.
    
    Supports:
    - Video files (mp4, avi, etc.)
    - Image sequences
    - Real-time camera capture
    - Generator-based lazy processing
    
    Example:
        stream = VideoStream("video.mp4")
        
        for result in stream.process_with(vlm, prompt="Describe what's happening"):
            print(f"Frame {result.frame_id}: {result.result}")
        
        # Or with callback
        stream.process_async(vlm, prompt="...", callback=handle_result)
    """
    
    def __init__(
        self,
        source: Union[str, List[Image.Image], Generator],
        fps: Optional[float] = None,
        max_frames: Optional[int] = None,
        skip_frames: int = 0,
        resize: Optional[Tuple[int, int]] = None,
    ):
        """
        Initialize video stream.
        
        Args:
            source: Video path, list of images, or generator
            fps: Override FPS (for sampling)
            max_frames: Maximum frames to process
            skip_frames: Skip every N frames
            resize: Resize frames to (width, height)
        """
        self.source = source
        self.fps = fps
        self.max_frames = max_frames
        self.skip_frames = skip_frames
        self.resize = resize
        
        self._frame_count = 0
        self._video_cap = None
    
    def __iter__(self) -> Iterator[StreamFrame]:
        """Iterate over frames"""
        return self._iter_frames()
    
    def _iter_frames(self) -> Generator[StreamFrame, None, None]:
        """Generate frames from source"""
        
        if isinstance(self.source, str):
            # Video file
            yield from self._iter_video_file(self.source)
        elif isinstance(self.source, list):
            # List of images
            yield from self._iter_image_list(self.source)
        elif hasattr(self.source, '__iter__'):
            # Generator or iterable
            yield from self._iter_generator(self.source)
        else:
            raise ValueError(f"Unknown source type: {type(self.source)}")
    
    def _iter_video_file(self, path: str) -> Generator[StreamFrame, None, None]:
        """Iterate over video file frames"""
        try:
            import cv2
        except ImportError:
            raise ImportError("OpenCV required for video processing: pip install opencv-python")
        
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        
        self._video_cap = cap
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        target_fps = self.fps or source_fps
        frame_interval = max(1, int(source_fps / target_fps))
        
        frame_id = 0
        processed = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames
                if frame_id % (self.skip_frames + 1) != 0:
                    frame_id += 1
                    continue
                
                # FPS sampling
                if frame_id % frame_interval != 0:
                    frame_id += 1
                    continue
                
                # Max frames check
                if self.max_frames and processed >= self.max_frames:
                    break
                
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                
                # Resize if needed
                if self.resize:
                    image = image.resize(self.resize, Image.LANCZOS)
                
                yield StreamFrame(
                    image=image,
                    frame_id=frame_id,
                    timestamp=frame_id / source_fps,
                    metadata={
                        "source_fps": source_fps,
                        "total_frames": total_frames,
                    }
                )
                
                processed += 1
                frame_id += 1
        finally:
            cap.release()
            self._video_cap = None
    
    def _iter_image_list(self, images: List[Image.Image]) -> Generator[StreamFrame, None, None]:
        """Iterate over image list"""
        for i, img in enumerate(images):
            if self.max_frames and i >= self.max_frames:
                break
            
            if self.resize:
                img = img.resize(self.resize, Image.LANCZOS)
            
            yield StreamFrame(
                image=img,
                frame_id=i,
                timestamp=i / (self.fps or 30),
            )
    
    def _iter_generator(self, gen) -> Generator[StreamFrame, None, None]:
        """Iterate over generator"""
        for i, item in enumerate(gen):
            if self.max_frames and i >= self.max_frames:
                break
            
            if isinstance(item, Image.Image):
                image = item
            elif isinstance(item, np.ndarray):
                image = Image.fromarray(item)
            elif isinstance(item, StreamFrame):
                yield item
                continue
            else:
                raise ValueError(f"Unknown frame type: {type(item)}")
            
            if self.resize:
                image = image.resize(self.resize, Image.LANCZOS)
            
            yield StreamFrame(
                image=image,
                frame_id=i,
                timestamp=i / (self.fps or 30),
            )
    
    def process_with(
        self,
        model: Any,
        prompt: str = "",
        task: str = "query",
        **kwargs,
    ) -> Generator[StreamResult, None, None]:
        """
        Process stream with a VLM model.
        
        Yields StreamResult for each frame.
        
        Args:
            model: VLM model instance
            prompt: Query/prompt for each frame
            task: Task type (query, caption, detect, etc.)
        """
        for frame in self:
            start_time = time.time()
            
            # Process based on task
            if task == "query" and hasattr(model, 'query'):
                result = model.query(frame.image, prompt)
                output = result.answer or result.text
            elif task == "caption" and hasattr(model, 'caption'):
                result = model.caption(frame.image)
                output = result.caption or result.text
            elif task == "detect" and hasattr(model, 'detect'):
                result = model.detect(frame.image, prompt)
                output = result.boxes
            elif task == "ocr" and hasattr(model, 'ocr'):
                result = model.ocr(frame.image)
                output = result.text
            else:
                # Generic call
                result = model(frame.image, prompt, task=task, **kwargs)
                output = result
            
            processing_time = time.time() - start_time
            
            yield StreamResult(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                result=output,
                processing_time=processing_time,
                metadata=frame.metadata,
            )
    
    def process_async(
        self,
        model: Any,
        prompt: str = "",
        task: str = "query",
        callback: Optional[Callable[[StreamResult], None]] = None,
        num_workers: int = 1,
        **kwargs,
    ) -> "StreamProcessor":
        """
        Process stream asynchronously in background thread.
        
        Args:
            model: VLM model
            prompt: Query/prompt
            task: Task type
            callback: Function called with each result
            num_workers: Number of worker threads
            
        Returns:
            StreamProcessor handle for control
        """
        processor = StreamProcessor(
            stream=self,
            model=model,
            prompt=prompt,
            task=task,
            callback=callback,
            num_workers=num_workers,
            **kwargs,
        )
        processor.start()
        return processor


class StreamProcessor:
    """Background processor for async stream processing"""
    
    def __init__(
        self,
        stream: VideoStream,
        model: Any,
        prompt: str,
        task: str,
        callback: Optional[Callable],
        num_workers: int = 1,
        **kwargs,
    ):
        self.stream = stream
        self.model = model
        self.prompt = prompt
        self.task = task
        self.callback = callback
        self.num_workers = num_workers
        self.kwargs = kwargs
        
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._results: Queue = Queue()
        self._processed = 0
        self._errors: List[Exception] = []
    
    def start(self):
        """Start background processing"""
        self._running = True
        self._thread = threading.Thread(target=self._process_loop, daemon=True)
        self._thread.start()
    
    def stop(self):
        """Stop processing"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
    
    def get_result(self, timeout: float = 1.0) -> Optional[StreamResult]:
        """Get next result from queue"""
        try:
            return self._results.get(timeout=timeout)
        except Empty:
            return None
    
    def get_all_results(self) -> List[StreamResult]:
        """Get all available results"""
        results = []
        while not self._results.empty():
            try:
                results.append(self._results.get_nowait())
            except Empty:
                break
        return results
    
    @property
    def is_running(self) -> bool:
        return self._running
    
    @property
    def processed_count(self) -> int:
        return self._processed
    
    def _process_loop(self):
        """Main processing loop"""
        try:
            for result in self.stream.process_with(
                self.model,
                self.prompt,
                self.task,
                **self.kwargs,
            ):
                if not self._running:
                    break
                
                self._results.put(result)
                self._processed += 1
                
                if self.callback:
                    try:
                        self.callback(result)
                    except Exception as e:
                        logger.error(f"Callback error: {e}")
        except Exception as e:
            self._errors.append(e)
            logger.error(f"Stream processing error: {e}")
        finally:
            self._running = False


class ConversationSession:
    """
    Streaming chat/conversation with VLM.
    
    Maintains conversation history for context-aware responses.
    
    Example:
        session = ConversationSession(model)
        
        # With image
        response = session.chat("What's in this image?", image=photo)
        print(response)
        
        # Follow-up (uses context)
        response = session.chat("How many people?")
        print(response)
        
        # Stream response token by token
        for token in session.stream_chat("Describe in detail"):
            print(token, end="", flush=True)
    """
    
    def __init__(
        self,
        model: Any,
        system_prompt: Optional[str] = None,
        max_history: int = 10,
    ):
        """
        Initialize conversation session.
        
        Args:
            model: VLM model instance
            system_prompt: Optional system prompt
            max_history: Maximum conversation turns to keep
        """
        self.model = model
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.history: deque = deque(maxlen=max_history)
        self._last_image: Optional[Image.Image] = None
    
    def chat(
        self,
        message: str,
        image: Optional[Union[Image.Image, str, np.ndarray]] = None,
    ) -> str:
        """
        Send message and get response.
        
        Args:
            message: User message
            image: Optional image for this turn
            
        Returns:
            Assistant response
        """
        # Load image if needed
        if image is not None:
            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            elif isinstance(image, np.ndarray):
                image = Image.fromarray(image).convert("RGB")
            self._last_image = image
        
        # Use last image if available
        current_image = image or self._last_image
        
        # Add user turn
        self.history.append(ConversationTurn(
            role="user",
            content=message,
            image=current_image,
        ))
        
        # Build prompt with context
        full_prompt = self._build_prompt(message)
        
        # Get response
        if current_image and hasattr(self.model, 'query'):
            result = self.model.query(current_image, full_prompt)
            response = result.answer or result.text
        elif hasattr(self.model, 'chat'):
            # Native chat interface
            messages = self._format_messages()
            response = self.model.chat(messages)
        else:
            # Fallback
            result = self.model(current_image, full_prompt)
            response = result.text if hasattr(result, 'text') else str(result)
        
        # Add assistant turn
        self.history.append(ConversationTurn(
            role="assistant",
            content=response,
        ))
        
        return response
    
    def stream_chat(
        self,
        message: str,
        image: Optional[Union[Image.Image, str, np.ndarray]] = None,
    ) -> Generator[str, None, None]:
        """
        Stream response token by token.
        
        Note: Requires model to support streaming generation.
        Falls back to word-by-word simulation if not supported.
        """
        # Load image
        if image is not None:
            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            elif isinstance(image, np.ndarray):
                image = Image.fromarray(image).convert("RGB")
            self._last_image = image
        
        current_image = image or self._last_image
        
        self.history.append(ConversationTurn(
            role="user",
            content=message,
            image=current_image,
        ))
        
        full_prompt = self._build_prompt(message)
        
        # Check for native streaming support
        if hasattr(self.model, 'stream_generate'):
            for token in self.model.stream_generate(current_image, full_prompt):
                yield token
            return
        
        # Fallback: get full response and simulate streaming
        if current_image and hasattr(self.model, 'query'):
            result = self.model.query(current_image, full_prompt)
            response = result.answer or result.text
        else:
            result = self.model(current_image, full_prompt)
            response = result.text if hasattr(result, 'text') else str(result)
        
        # Simulate word-by-word streaming
        words = response.split()
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
            time.sleep(0.02)  # Small delay for streaming effect
        
        self.history.append(ConversationTurn(
            role="assistant",
            content=response,
        ))
    
    def reset(self):
        """Clear conversation history"""
        self.history.clear()
        self._last_image = None
    
    def _build_prompt(self, message: str) -> str:
        """Build prompt with conversation context"""
        parts = []
        
        if self.system_prompt:
            parts.append(f"System: {self.system_prompt}")
        
        # Add recent history for context
        for turn in list(self.history)[:-1]:  # Exclude current turn
            parts.append(f"{turn.role.capitalize()}: {turn.content}")
        
        parts.append(f"User: {message}")
        
        return "\n".join(parts)
    
    def _format_messages(self) -> List[Dict]:
        """Format history for chat interface"""
        messages = []
        
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        
        for turn in self.history:
            msg = {"role": turn.role, "content": turn.content}
            if turn.image:
                msg["images"] = [turn.image]
            messages.append(msg)
        
        return messages


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def stream_video(
    video_path: str,
    model: Any,
    prompt: str = "Describe what's happening",
    fps: float = 1.0,
    **kwargs,
) -> Generator[StreamResult, None, None]:
    """
    Stream process a video file.
    
    Example:
        for result in stream_video("video.mp4", model, fps=2):
            print(f"Frame {result.frame_id}: {result.result}")
    """
    stream = VideoStream(video_path, fps=fps, **kwargs)
    yield from stream.process_with(model, prompt, task="query")


def stream_camera(
    model: Any,
    prompt: str = "Describe what you see",
    camera_id: int = 0,
    **kwargs,
) -> Generator[StreamResult, None, None]:
    """
    Stream process from camera.
    
    Example:
        for result in stream_camera(model, "What's in frame?"):
            print(result.result)
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("OpenCV required: pip install opencv-python")
    
    def camera_generator():
        cap = cv2.VideoCapture(camera_id)
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield Image.fromarray(frame_rgb)
        finally:
            cap.release()
    
    stream = VideoStream(camera_generator(), **kwargs)
    yield from stream.process_with(model, prompt, task="query")


def create_chat_session(
    model: Any,
    system_prompt: Optional[str] = None,
) -> ConversationSession:
    """Create a new conversation session"""
    return ConversationSession(model, system_prompt=system_prompt)
