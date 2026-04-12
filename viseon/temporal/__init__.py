"""
Temporal Analysis Module

Advanced temporal understanding for Desktop AI Agents:
- Frame differencing and change detection
- Animation and transition detection  
- Loading state recognition
- Motion tracking
- Workflow recording and playback
- Video analysis and action recognition
- UI state machine detection

Enables the thinking model to understand time-based visual changes.
"""

import gc
import hashlib
import json
import logging
import os
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class ChangeType(Enum):
    """Types of screen changes"""
    NONE = "none"
    MINOR = "minor"           # Small text changes, cursor blink
    MODERATE = "moderate"     # Element state changes
    MAJOR = "major"           # New elements appeared
    COMPLETE = "complete"     # Full screen change (navigation)


class AnimationType(Enum):
    """Types of animations"""
    NONE = "none"
    LOADING_SPINNER = "loading_spinner"
    PROGRESS_BAR = "progress_bar"
    FADE_IN = "fade_in"
    FADE_OUT = "fade_out"
    SLIDE_LEFT = "slide_left"
    SLIDE_RIGHT = "slide_right"
    SLIDE_UP = "slide_up"
    SLIDE_DOWN = "slide_down"
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"
    PULSE = "pulse"
    SKELETON = "skeleton"      # Skeleton loading
    SHIMMER = "shimmer"        # Shimmer effect
    BOUNCE = "bounce"
    CUSTOM = "custom"


class TransitionType(Enum):
    """Screen transition types"""
    NONE = "none"
    PAGE_LOAD = "page_load"
    MODAL_OPEN = "modal_open"
    MODAL_CLOSE = "modal_close"
    NAVIGATION = "navigation"
    TAB_SWITCH = "tab_switch"
    MENU_EXPAND = "menu_expand"
    MENU_COLLAPSE = "menu_collapse"
    DRAWER_OPEN = "drawer_open"
    DRAWER_CLOSE = "drawer_close"
    TOOLTIP = "tooltip"
    DROPDOWN = "dropdown"


class LoadingState(Enum):
    """Loading states"""
    IDLE = "idle"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"
    TIMEOUT = "timeout"


@dataclass
class FrameDiff:
    """Difference between two frames"""
    frame_a_time: float
    frame_b_time: float
    change_percentage: float
    change_type: ChangeType
    changed_regions: List[Tuple[int, int, int, int]]  # [(x, y, w, h), ...]
    diff_hash: str
    
    def to_dict(self) -> Dict:
        return {
            "time_delta_ms": (self.frame_b_time - self.frame_a_time) * 1000,
            "change_percentage": round(self.change_percentage, 2),
            "change_type": self.change_type.value,
            "changed_regions": self.changed_regions,
        }


@dataclass
class AnimationEvent:
    """Detected animation event"""
    animation_type: AnimationType
    start_time: float
    duration_ms: float
    region: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    is_active: bool = True
    properties: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "type": self.animation_type.value,
            "start_time": self.start_time,
            "duration_ms": self.duration_ms,
            "region": self.region,
            "confidence": self.confidence,
            "is_active": self.is_active,
            "properties": self.properties,
        }


@dataclass
class TransitionEvent:
    """Screen transition event"""
    transition_type: TransitionType
    timestamp: float
    before_hash: str
    after_hash: str
    description: str
    affected_region: Optional[Tuple[int, int, int, int]] = None
    
    def to_dict(self) -> Dict:
        return {
            "type": self.transition_type.value,
            "timestamp": self.timestamp,
            "description": self.description,
            "affected_region": self.affected_region,
        }


@dataclass
class WorkflowStep:
    """A step in a recorded workflow"""
    step_id: int
    timestamp: float
    screen_hash: str
    thumbnail_path: Optional[str]
    description: str
    action_taken: Optional[str]  # What action led here
    element_clicked: Optional[Dict[str, Any]]
    text_entered: Optional[str]
    duration_ms: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            "step_id": self.step_id,
            "timestamp": self.timestamp,
            "description": self.description,
            "action_taken": self.action_taken,
            "element_clicked": self.element_clicked,
            "text_entered": self.text_entered,
            "duration_ms": self.duration_ms,
        }


@dataclass
class Workflow:
    """A recorded workflow"""
    workflow_id: str
    name: str
    created_at: float
    steps: List[WorkflowStep]
    total_duration_ms: float
    success: bool = True
    
    def to_dict(self) -> Dict:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "created_at": datetime.fromtimestamp(self.created_at).isoformat(),
            "steps": [s.to_dict() for s in self.steps],
            "total_duration_ms": self.total_duration_ms,
            "step_count": len(self.steps),
            "success": self.success,
        }


@dataclass
class VideoSegment:
    """A segment from video analysis"""
    start_time_ms: float
    end_time_ms: float
    action_type: str
    description: str
    confidence: float
    key_frame: Optional[Image.Image] = None


# =============================================================================
# FRAME DIFFERENCING
# =============================================================================

class FrameAnalyzer:
    """
    Analyzes differences between frames for change detection.
    
    Example:
        analyzer = FrameAnalyzer()
        
        # Compare two frames
        diff = analyzer.compare(frame1, frame2)
        print(f"Changed: {diff.change_percentage}%")
        
        # Get change regions
        for region in diff.changed_regions:
            print(f"Region: {region}")
    """
    
    # Thresholds for change classification
    MINOR_THRESHOLD = 0.5      # < 0.5% = minor
    MODERATE_THRESHOLD = 5.0   # < 5% = moderate
    MAJOR_THRESHOLD = 30.0     # < 30% = major
    
    def __init__(self, resize_for_diff: Tuple[int, int] = (512, 512)):
        self.resize_for_diff = resize_for_diff
        self._last_frame: Optional[np.ndarray] = None
        self._last_time: float = 0
    
    def compare(
        self,
        frame_a: Image.Image,
        frame_b: Image.Image,
        threshold: int = 30,
    ) -> FrameDiff:
        """
        Compare two frames and return difference info.
        
        Args:
            frame_a: First frame
            frame_b: Second frame
            threshold: Pixel difference threshold (0-255)
            
        Returns:
            FrameDiff with change details
        """
        time_a = getattr(frame_a, '_timestamp', time.time())
        time_b = getattr(frame_b, '_timestamp', time.time())
        
        # Resize for efficient comparison
        a_resized = frame_a.resize(self.resize_for_diff).convert('RGB')
        b_resized = frame_b.resize(self.resize_for_diff).convert('RGB')
        
        # Convert to numpy
        arr_a = np.array(a_resized, dtype=np.float32)
        arr_b = np.array(b_resized, dtype=np.float32)
        
        # Compute difference
        diff = np.abs(arr_a - arr_b)
        change_mask = (diff > threshold).any(axis=2)
        
        # Calculate percentage
        change_pct = change_mask.mean() * 100
        
        # Classify change
        if change_pct < 0.1:
            change_type = ChangeType.NONE
        elif change_pct < self.MINOR_THRESHOLD:
            change_type = ChangeType.MINOR
        elif change_pct < self.MODERATE_THRESHOLD:
            change_type = ChangeType.MODERATE
        elif change_pct < self.MAJOR_THRESHOLD:
            change_type = ChangeType.MAJOR
        else:
            change_type = ChangeType.COMPLETE
        
        # Find changed regions
        regions = self._find_change_regions(change_mask, frame_a.size)
        
        # Compute hash
        diff_hash = hashlib.md5(change_mask.tobytes()).hexdigest()[:8]
        
        return FrameDiff(
            frame_a_time=time_a,
            frame_b_time=time_b,
            change_percentage=change_pct,
            change_type=change_type,
            changed_regions=regions,
            diff_hash=diff_hash,
        )
    
    def _find_change_regions(
        self,
        mask: np.ndarray,
        original_size: Tuple[int, int],
    ) -> List[Tuple[int, int, int, int]]:
        """Find bounding boxes of changed regions"""
        if not mask.any():
            return []
        
        regions = []
        
        # Simple connected components via row/column analysis
        rows_changed = np.any(mask, axis=1)
        cols_changed = np.any(mask, axis=0)
        
        if rows_changed.any() and cols_changed.any():
            # Find bounding box
            y_indices = np.where(rows_changed)[0]
            x_indices = np.where(cols_changed)[0]
            
            y_start, y_end = y_indices[0], y_indices[-1] + 1
            x_start, x_end = x_indices[0], x_indices[-1] + 1
            
            # Scale back to original size
            scale_x = original_size[0] / mask.shape[1]
            scale_y = original_size[1] / mask.shape[0]
            
            region = (
                int(x_start * scale_x),
                int(y_start * scale_y),
                int((x_end - x_start) * scale_x),
                int((y_end - y_start) * scale_y),
            )
            regions.append(region)
        
        return regions
    
    def update(self, frame: Image.Image) -> Optional[FrameDiff]:
        """
        Update with new frame and return diff from last frame.
        
        Useful for continuous monitoring.
        """
        frame._timestamp = time.time()
        
        if self._last_frame is None:
            self._last_frame = frame
            self._last_time = time.time()
            return None
        
        diff = self.compare(self._last_frame, frame)
        self._last_frame = frame
        self._last_time = time.time()
        
        return diff
    
    def get_diff_image(
        self,
        frame_a: Image.Image,
        frame_b: Image.Image,
        highlight_color: Tuple[int, int, int] = (255, 0, 0),
    ) -> Image.Image:
        """Create visualization of differences"""
        # Compute absolute difference
        diff = ImageChops.difference(frame_a, frame_b)
        
        # Enhance visibility
        result = frame_b.copy().convert('RGBA')
        diff_arr = np.array(diff.convert('L'))
        
        # Create highlight overlay
        overlay = Image.new('RGBA', result.size, (0, 0, 0, 0))
        overlay_arr = np.array(overlay)
        
        # Highlight changed pixels
        mask = diff_arr > 30
        overlay_arr[mask] = [*highlight_color, 128]
        
        overlay = Image.fromarray(overlay_arr, 'RGBA')
        result = Image.alpha_composite(result, overlay)
        
        return result.convert('RGB')


# =============================================================================
# ANIMATION DETECTION
# =============================================================================

class AnimationDetector:
    """
    Detects animations and visual effects on screen.
    
    Example:
        detector = AnimationDetector()
        
        # Start monitoring
        detector.start_monitoring()
        time.sleep(3)
        
        # Check for animations
        animations = detector.get_detected_animations()
        for anim in animations:
            print(f"{anim.animation_type}: {anim.duration_ms}ms")
    """
    
    def __init__(
        self,
        sample_rate_ms: int = 100,
        buffer_size: int = 30,
    ):
        self.sample_rate_ms = sample_rate_ms
        self.buffer_size = buffer_size
        
        self._frame_buffer: deque = deque(maxlen=buffer_size)
        self._detected_animations: List[AnimationEvent] = []
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._vlm = None
    
    def _get_vlm(self):
        """Get VLM for analysis"""
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def _capture_screen(self) -> Image.Image:
        """Capture current screen"""
        from ..tools.implementations import _capture_screen
        img = _capture_screen()
        img._timestamp = time.time()
        return img
    
    def analyze_for_animations(
        self,
        frames: List[Image.Image],
    ) -> List[AnimationEvent]:
        """
        Analyze a sequence of frames for animations.
        
        Args:
            frames: List of frames with timestamps
            
        Returns:
            Detected animations
        """
        if len(frames) < 2:
            return []
        
        animations = []
        analyzer = FrameAnalyzer()
        
        # Analyze frame-to-frame changes
        change_history = []
        for i in range(1, len(frames)):
            diff = analyzer.compare(frames[i-1], frames[i])
            change_history.append(diff)
        
        # Detect repetitive changes (loading spinners, pulses)
        if self._detect_repetitive_pattern(change_history):
            animations.append(AnimationEvent(
                animation_type=AnimationType.LOADING_SPINNER,
                start_time=frames[0]._timestamp,
                duration_ms=(frames[-1]._timestamp - frames[0]._timestamp) * 1000,
                region=change_history[0].changed_regions[0] if change_history[0].changed_regions else (0, 0, 100, 100),
                confidence=0.8,
            ))
        
        # Detect progress bar
        progress = self._detect_progress_bar(frames)
        if progress:
            animations.append(progress)
        
        # Detect fade effects
        fade = self._detect_fade(frames)
        if fade:
            animations.append(fade)
        
        # Detect slide animations
        slide = self._detect_slide(frames)
        if slide:
            animations.append(slide)
        
        return animations
    
    def _detect_repetitive_pattern(self, changes: List[FrameDiff]) -> bool:
        """Detect repetitive change patterns (spinners)"""
        if len(changes) < 4:
            return False
        
        # Check if changes occur at regular intervals with similar magnitude
        magnitudes = [c.change_percentage for c in changes]
        
        if all(0.1 < m < 5.0 for m in magnitudes):
            # All changes are small but consistent
            std = np.std(magnitudes)
            mean = np.mean(magnitudes)
            if std < mean * 0.5:  # Low variance
                return True
        
        return False
    
    def _detect_progress_bar(self, frames: List[Image.Image]) -> Optional[AnimationEvent]:
        """Detect progress bar animation"""
        if len(frames) < 3:
            return None
        
        # Look for horizontal line that extends over time
        analyzer = FrameAnalyzer()
        
        for i in range(2, len(frames)):
            diff1 = analyzer.compare(frames[i-2], frames[i-1])
            diff2 = analyzer.compare(frames[i-1], frames[i])
            
            # Check if both have changes in similar horizontal region
            if diff1.changed_regions and diff2.changed_regions:
                r1 = diff1.changed_regions[0]
                r2 = diff2.changed_regions[0]
                
                # Same vertical position, extending horizontally
                if abs(r1[1] - r2[1]) < 20 and r2[0] > r1[0]:
                    return AnimationEvent(
                        animation_type=AnimationType.PROGRESS_BAR,
                        start_time=frames[0]._timestamp,
                        duration_ms=(frames[-1]._timestamp - frames[0]._timestamp) * 1000,
                        region=(r1[0], r1[1], r2[0] + r2[2] - r1[0], max(r1[3], r2[3])),
                        confidence=0.7,
                    )
        
        return None
    
    def _detect_fade(self, frames: List[Image.Image]) -> Optional[AnimationEvent]:
        """Detect fade in/out animation"""
        if len(frames) < 3:
            return None
        
        # Analyze brightness changes
        brightness = []
        for frame in frames:
            arr = np.array(frame.convert('L'))
            brightness.append(arr.mean())
        
        # Check for consistent increase (fade in) or decrease (fade out)
        diffs = [brightness[i+1] - brightness[i] for i in range(len(brightness)-1)]
        
        if all(d > 1 for d in diffs):  # Consistent increase
            return AnimationEvent(
                animation_type=AnimationType.FADE_IN,
                start_time=frames[0]._timestamp,
                duration_ms=(frames[-1]._timestamp - frames[0]._timestamp) * 1000,
                region=(0, 0, frames[0].width, frames[0].height),
                confidence=0.6,
            )
        elif all(d < -1 for d in diffs):  # Consistent decrease
            return AnimationEvent(
                animation_type=AnimationType.FADE_OUT,
                start_time=frames[0]._timestamp,
                duration_ms=(frames[-1]._timestamp - frames[0]._timestamp) * 1000,
                region=(0, 0, frames[0].width, frames[0].height),
                confidence=0.6,
            )
        
        return None
    
    def _detect_slide(self, frames: List[Image.Image]) -> Optional[AnimationEvent]:
        """Detect slide animations"""
        if len(frames) < 3:
            return None
        
        analyzer = FrameAnalyzer()
        
        # Track centroid of change region
        centroids = []
        for i in range(1, len(frames)):
            diff = analyzer.compare(frames[i-1], frames[i])
            if diff.changed_regions:
                r = diff.changed_regions[0]
                centroids.append((r[0] + r[2]//2, r[1] + r[3]//2))
        
        if len(centroids) < 2:
            return None
        
        # Check for consistent movement direction
        x_movement = [centroids[i+1][0] - centroids[i][0] for i in range(len(centroids)-1)]
        y_movement = [centroids[i+1][1] - centroids[i][1] for i in range(len(centroids)-1)]
        
        avg_x = np.mean(x_movement)
        avg_y = np.mean(y_movement)
        
        anim_type = None
        if abs(avg_x) > 10 and abs(avg_x) > abs(avg_y):
            anim_type = AnimationType.SLIDE_RIGHT if avg_x > 0 else AnimationType.SLIDE_LEFT
        elif abs(avg_y) > 10:
            anim_type = AnimationType.SLIDE_DOWN if avg_y > 0 else AnimationType.SLIDE_UP
        
        if anim_type:
            return AnimationEvent(
                animation_type=anim_type,
                start_time=frames[0]._timestamp,
                duration_ms=(frames[-1]._timestamp - frames[0]._timestamp) * 1000,
                region=(0, 0, frames[0].width, frames[0].height),
                confidence=0.65,
                properties={"direction": anim_type.value, "speed_px_per_frame": abs(avg_x) + abs(avg_y)},
            )
        
        return None
    
    def detect_loading_state(
        self,
        frame: Image.Image,
    ) -> LoadingState:
        """
        Detect if screen shows loading state.
        
        Uses VLM for accurate detection of:
        - Loading spinners
        - Progress bars
        - Skeleton screens
        - "Loading..." text
        """
        vlm = self._get_vlm()
        
        result = vlm.query(
            frame,
            """Is this screen showing a loading state? Look for:
1. Loading spinners or circular progress
2. Progress bars
3. Skeleton placeholders (gray boxes)
4. "Loading..." or "Please wait" text
5. Shimmer effects

Answer: LOADING or IDLE or ERROR, then explain briefly."""
        )
        
        text = (result.answer or result.text).lower()
        
        if "loading" in text.split()[0]:
            return LoadingState.LOADING
        elif "error" in text.split()[0]:
            return LoadingState.ERROR
        else:
            return LoadingState.IDLE
    
    def start_monitoring(self):
        """Start background animation monitoring"""
        if self._monitoring:
            return
        
        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
    
    def stop_monitoring(self):
        """Stop monitoring"""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=1)
    
    def _monitor_loop(self):
        """Background monitoring loop"""
        while self._monitoring:
            try:
                frame = self._capture_screen()
                self._frame_buffer.append(frame)
                
                # Analyze when buffer is full
                if len(self._frame_buffer) >= self.buffer_size:
                    frames = list(self._frame_buffer)
                    animations = self.analyze_for_animations(frames)
                    self._detected_animations.extend(animations)
                    
            except Exception as e:
                logger.error(f"Monitoring error: {e}")
            
            time.sleep(self.sample_rate_ms / 1000)
    
    def get_detected_animations(self) -> List[AnimationEvent]:
        """Get all detected animations"""
        return self._detected_animations.copy()
    
    def clear_detections(self):
        """Clear detected animations"""
        self._detected_animations.clear()


# =============================================================================
# TRANSITION DETECTOR
# =============================================================================

class TransitionDetector:
    """
    Detects UI transitions (navigation, modals, menus).
    
    Example:
        detector = TransitionDetector()
        
        # Detect transition
        transition = detector.detect(before_frame, after_frame)
        if transition:
            print(f"Transition: {transition.transition_type}")
    """
    
    def __init__(self):
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def detect(
        self,
        before: Image.Image,
        after: Image.Image,
    ) -> Optional[TransitionEvent]:
        """
        Detect what type of transition occurred.
        """
        analyzer = FrameAnalyzer()
        diff = analyzer.compare(before, after)
        
        if diff.change_type == ChangeType.NONE:
            return None
        
        # Use VLM for accurate classification
        vlm = self._get_vlm()
        
        result = vlm.query(
            after,
            f"""The screen changed {diff.change_percentage:.1f}%. What type of transition occurred?
Options:
- PAGE_LOAD (new page loaded)
- MODAL_OPEN (popup/dialog appeared)
- MODAL_CLOSE (popup closed)
- NAVIGATION (moved to different section)
- TAB_SWITCH (switched tabs)
- MENU_EXPAND (menu opened)
- MENU_COLLAPSE (menu closed)
- DRAWER_OPEN (sidebar appeared)
- TOOLTIP (tooltip shown)
- DROPDOWN (dropdown opened)
- NONE (no significant transition)

Answer with the option name, then briefly describe what changed."""
        )
        
        text = result.answer or result.text
        
        # Parse transition type
        transition_type = TransitionType.NONE
        for t in TransitionType:
            if t.value.upper() in text.upper():
                transition_type = t
                break
        
        if transition_type == TransitionType.NONE and diff.change_type in [ChangeType.MAJOR, ChangeType.COMPLETE]:
            transition_type = TransitionType.NAVIGATION  # Default for big changes
        
        if transition_type == TransitionType.NONE:
            return None
        
        return TransitionEvent(
            transition_type=transition_type,
            timestamp=time.time(),
            before_hash=hashlib.md5(before.tobytes()[:10000]).hexdigest()[:8],
            after_hash=hashlib.md5(after.tobytes()[:10000]).hexdigest()[:8],
            description=text,
            affected_region=diff.changed_regions[0] if diff.changed_regions else None,
        )
    
    def wait_for_transition(
        self,
        expected_type: Optional[TransitionType] = None,
        timeout_seconds: float = 10.0,
    ) -> Optional[TransitionEvent]:
        """
        Wait for a specific transition to occur.
        """
        from ..tools.implementations import _capture_screen
        
        start = time.time()
        before = _capture_screen()
        
        while time.time() - start < timeout_seconds:
            time.sleep(0.2)
            after = _capture_screen()
            
            transition = self.detect(before, after)
            if transition:
                if expected_type is None or transition.transition_type == expected_type:
                    return transition
            
            before = after
        
        return None


# =============================================================================
# WORKFLOW RECORDER
# =============================================================================

class WorkflowRecorder:
    """
    Records user workflows for learning and replay.
    
    Example:
        recorder = WorkflowRecorder()
        
        # Start recording
        recorder.start("login_flow")
        
        # Record steps (called when actions happen)
        recorder.record_step("Opened login page")
        recorder.record_action("clicked", {"element": "email field"})
        
        # Stop and save
        workflow = recorder.stop()
        recorder.save(workflow, "workflows/login.json")
    """
    
    def __init__(self, save_dir: Optional[Path] = None):
        self.save_dir = Path(save_dir) if save_dir else Path.home() / ".cache" / "viseon" / "workflows"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self._recording = False
        self._current_workflow: Optional[Workflow] = None
        self._steps: List[WorkflowStep] = []
        self._step_counter = 0
        self._start_time = 0
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def _capture_screen(self) -> Image.Image:
        from ..tools.implementations import _capture_screen
        return _capture_screen()
    
    def start(self, name: str):
        """Start recording a workflow"""
        if self._recording:
            self.stop()
        
        self._recording = True
        self._steps = []
        self._step_counter = 0
        self._start_time = time.time()
        
        workflow_id = f"wf_{int(self._start_time)}_{name.replace(' ', '_')}"
        
        self._current_workflow = Workflow(
            workflow_id=workflow_id,
            name=name,
            created_at=self._start_time,
            steps=[],
            total_duration_ms=0,
        )
        
        # Record initial state
        self.record_step("Initial state", action=None)
        
        logger.info(f"Started recording workflow: {name}")
    
    def record_step(
        self,
        description: Optional[str] = None,
        action: Optional[str] = None,
        element: Optional[Dict[str, Any]] = None,
        text_entered: Optional[str] = None,
    ):
        """Record a workflow step"""
        if not self._recording:
            return
        
        self._step_counter += 1
        timestamp = time.time()
        
        # Capture screen
        image = self._capture_screen()
        screen_hash = hashlib.md5(image.tobytes()[:10000]).hexdigest()[:8]
        
        # Save thumbnail
        thumb = image.copy()
        thumb.thumbnail((256, 256))
        thumb_path = self.save_dir / "thumbnails" / f"{self._current_workflow.workflow_id}_{self._step_counter}.jpg"
        thumb_path.parent.mkdir(exist_ok=True)
        thumb.save(thumb_path, "JPEG", quality=80)
        
        # Auto-describe if not provided
        if description is None:
            vlm = self._get_vlm()
            result = vlm.query(image, "Briefly describe this screen state in one sentence.")
            description = result.answer or result.text
        
        # Calculate duration from last step
        duration = 0
        if self._steps:
            duration = (timestamp - self._steps[-1].timestamp) * 1000
        
        step = WorkflowStep(
            step_id=self._step_counter,
            timestamp=timestamp,
            screen_hash=screen_hash,
            thumbnail_path=str(thumb_path),
            description=description,
            action_taken=action,
            element_clicked=element,
            text_entered=text_entered,
            duration_ms=duration,
        )
        
        self._steps.append(step)
        logger.debug(f"Recorded step {self._step_counter}: {description[:50]}...")
    
    def record_action(
        self,
        action_type: str,  # "click", "type", "scroll", etc.
        details: Dict[str, Any],
    ):
        """Record an action and its effect"""
        action_str = f"{action_type}: {json.dumps(details)}"
        self.record_step(action=action_str, element=details.get("element"))
    
    def stop(self) -> Optional[Workflow]:
        """Stop recording and return workflow"""
        if not self._recording:
            return None
        
        self._recording = False
        
        if self._current_workflow:
            self._current_workflow.steps = self._steps
            self._current_workflow.total_duration_ms = (time.time() - self._start_time) * 1000
            
            workflow = self._current_workflow
            self._current_workflow = None
            
            logger.info(f"Stopped recording: {len(workflow.steps)} steps, {workflow.total_duration_ms:.0f}ms")
            return workflow
        
        return None
    
    def save(self, workflow: Workflow, path: Optional[str] = None) -> str:
        """Save workflow to file"""
        if path is None:
            path = self.save_dir / f"{workflow.workflow_id}.json"
        else:
            path = Path(path)
        
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(workflow.to_dict(), f, indent=2)
        
        return str(path)
    
    def load(self, path: str) -> Workflow:
        """Load workflow from file"""
        with open(path, 'r') as f:
            data = json.load(f)
        
        steps = [
            WorkflowStep(
                step_id=s["step_id"],
                timestamp=s["timestamp"],
                screen_hash="",
                thumbnail_path=None,
                description=s["description"],
                action_taken=s.get("action_taken"),
                element_clicked=s.get("element_clicked"),
                text_entered=s.get("text_entered"),
                duration_ms=s.get("duration_ms", 0),
            )
            for s in data.get("steps", [])
        ]
        
        return Workflow(
            workflow_id=data["workflow_id"],
            name=data["name"],
            created_at=datetime.fromisoformat(data["created_at"]).timestamp(),
            steps=steps,
            total_duration_ms=data["total_duration_ms"],
            success=data.get("success", True),
        )
    
    def list_workflows(self) -> List[str]:
        """List saved workflows"""
        return [f.stem for f in self.save_dir.glob("*.json")]


# =============================================================================
# VIDEO ANALYZER
# =============================================================================

class VideoAnalyzer:
    """
    Analyzes screen recordings for action recognition.
    
    Example:
        analyzer = VideoAnalyzer()
        
        # Analyze recording
        segments = analyzer.analyze("recording.mp4")
        for seg in segments:
            print(f"{seg.start_time_ms}ms: {seg.action_type} - {seg.description}")
    """
    
    def __init__(self, sample_fps: float = 2.0):
        self.sample_fps = sample_fps
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def analyze(
        self,
        video_path: str,
        start_time_s: float = 0,
        end_time_s: Optional[float] = None,
    ) -> List[VideoSegment]:
        """
        Analyze a video file.
        
        Args:
            video_path: Path to video file
            start_time_s: Start time in seconds
            end_time_s: End time in seconds
            
        Returns:
            List of detected action segments
        """
        try:
            import cv2
        except ImportError:
            raise ImportError("Video analysis requires: pip install opencv-python")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = total_frames / fps
        
        if end_time_s is None:
            end_time_s = duration_s
        
        segments = []
        frames = []
        frame_times = []
        
        # Sample frames
        sample_interval = int(fps / self.sample_fps)
        current_frame = int(start_time_s * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        
        while current_frame < min(end_time_s * fps, total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to PIL
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)
            pil_frame._timestamp = current_frame / fps
            
            frames.append(pil_frame)
            frame_times.append(current_frame / fps * 1000)  # ms
            
            current_frame += sample_interval
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        
        cap.release()
        
        if len(frames) < 2:
            return segments
        
        # Analyze frame sequences
        analyzer = FrameAnalyzer()
        vlm = self._get_vlm()
        
        i = 0
        while i < len(frames) - 1:
            diff = analyzer.compare(frames[i], frames[i+1])
            
            if diff.change_type in [ChangeType.MAJOR, ChangeType.COMPLETE]:
                # Significant change - analyze what happened
                result = vlm.query(
                    frames[i+1],
                    "What action or event just occurred? (e.g., click, navigation, typing, loading)"
                )
                
                segments.append(VideoSegment(
                    start_time_ms=frame_times[i],
                    end_time_ms=frame_times[i+1],
                    action_type="screen_change",
                    description=result.answer or result.text,
                    confidence=0.7,
                    key_frame=frames[i+1],
                ))
            
            i += 1
        
        return segments
    
    def extract_keyframes(
        self,
        video_path: str,
        max_frames: int = 10,
    ) -> List[Tuple[float, Image.Image]]:
        """
        Extract key frames from video (scene changes).
        
        Returns:
            List of (timestamp_ms, frame) tuples
        """
        try:
            import cv2
        except ImportError:
            raise ImportError("Video analysis requires: pip install opencv-python")
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        keyframes = []
        last_frame = None
        frame_idx = 0
        
        analyzer = FrameAnalyzer()
        
        while len(keyframes) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)
            
            if last_frame is None:
                keyframes.append((0, pil_frame))
            else:
                diff = analyzer.compare(last_frame, pil_frame)
                if diff.change_type in [ChangeType.MAJOR, ChangeType.COMPLETE]:
                    keyframes.append((frame_idx / fps * 1000, pil_frame))
            
            last_frame = pil_frame
            frame_idx += 1
        
        cap.release()
        return keyframes


# =============================================================================
# MOTION TRACKER
# =============================================================================

class MotionTracker:
    """
    Track motion and movement of elements across frames.
    
    Example:
        tracker = MotionTracker()
        
        # Track element
        positions = tracker.track_element(frames, "cursor")
        for pos in positions:
            print(f"t={pos['time']}: ({pos['x']}, {pos['y']})")
    """
    
    def __init__(self):
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def track_element(
        self,
        frames: List[Image.Image],
        element_description: str,
    ) -> List[Dict[str, Any]]:
        """
        Track an element across frames.
        
        Returns:
            List of positions with timestamps
        """
        vlm = self._get_vlm()
        positions = []
        
        for i, frame in enumerate(frames):
            result = vlm.query(
                frame,
                f"Find '{element_description}' and give its position as percentage from top-left (x%, y%). If not visible, say 'not visible'."
            )
            
            text = result.answer or result.text
            
            if "not visible" in text.lower():
                positions.append({
                    "frame": i,
                    "time": getattr(frame, '_timestamp', i),
                    "visible": False,
                    "x": None,
                    "y": None,
                })
            else:
                # Parse position
                import re
                match = re.search(r'(\d+(?:\.\d+)?)\s*%.*?(\d+(?:\.\d+)?)\s*%', text)
                if match:
                    x_pct = float(match.group(1))
                    y_pct = float(match.group(2))
                    positions.append({
                        "frame": i,
                        "time": getattr(frame, '_timestamp', i),
                        "visible": True,
                        "x": x_pct,
                        "y": y_pct,
                        "x_px": int((x_pct / 100) * frame.width),
                        "y_px": int((y_pct / 100) * frame.height),
                    })
        
        return positions
    
    def detect_motion_regions(
        self,
        frames: List[Image.Image],
        threshold: float = 5.0,
    ) -> List[Tuple[int, int, int, int]]:
        """
        Detect regions with motion across frames.
        
        Returns:
            Bounding boxes of motion regions
        """
        if len(frames) < 2:
            return []
        
        analyzer = FrameAnalyzer()
        all_regions = []
        
        for i in range(1, len(frames)):
            diff = analyzer.compare(frames[i-1], frames[i])
            if diff.change_percentage >= threshold:
                all_regions.extend(diff.changed_regions)
        
        # Merge overlapping regions
        return self._merge_regions(all_regions)
    
    def _merge_regions(
        self,
        regions: List[Tuple[int, int, int, int]],
    ) -> List[Tuple[int, int, int, int]]:
        """Merge overlapping regions"""
        if not regions:
            return []
        
        # Simple merge - combine all into one
        x_min = min(r[0] for r in regions)
        y_min = min(r[1] for r in regions)
        x_max = max(r[0] + r[2] for r in regions)
        y_max = max(r[1] + r[3] for r in regions)
        
        return [(x_min, y_min, x_max - x_min, y_max - y_min)]


# =============================================================================
# STABILITY DETECTOR
# =============================================================================

class StabilityDetector:
    """
    Detect when screen reaches stable state.
    
    Example:
        detector = StabilityDetector()
        
        # Wait for stability
        is_stable = detector.wait_for_stability(timeout=5.0)
    """
    
    def __init__(self, stability_threshold: float = 0.5):
        self.stability_threshold = stability_threshold
    
    def _capture_screen(self) -> Image.Image:
        from ..tools.implementations import _capture_screen
        img = _capture_screen()
        img._timestamp = time.time()
        return img
    
    def is_stable(
        self,
        sample_duration_ms: int = 500,
        num_samples: int = 3,
    ) -> bool:
        """
        Check if screen is currently stable.
        """
        analyzer = FrameAnalyzer()
        frames = []
        
        for _ in range(num_samples):
            frames.append(self._capture_screen())
            time.sleep(sample_duration_ms / 1000 / num_samples)
        
        # Check all pairs
        for i in range(1, len(frames)):
            diff = analyzer.compare(frames[i-1], frames[i])
            if diff.change_percentage > self.stability_threshold:
                return False
        
        return True
    
    def wait_for_stability(
        self,
        timeout_seconds: float = 10.0,
        stability_duration_ms: int = 1000,
        check_interval_ms: int = 200,
    ) -> bool:
        """
        Wait until screen is stable.
        
        Args:
            timeout_seconds: Maximum wait time
            stability_duration_ms: How long screen must be stable
            check_interval_ms: Check interval
            
        Returns:
            True if stable, False if timeout
        """
        start = time.time()
        stable_since = None
        last_frame = self._capture_screen()
        
        analyzer = FrameAnalyzer()
        
        while time.time() - start < timeout_seconds:
            time.sleep(check_interval_ms / 1000)
            current_frame = self._capture_screen()
            
            diff = analyzer.compare(last_frame, current_frame)
            
            if diff.change_percentage <= self.stability_threshold:
                if stable_since is None:
                    stable_since = time.time()
                elif (time.time() - stable_since) * 1000 >= stability_duration_ms:
                    return True
            else:
                stable_since = None
            
            last_frame = current_frame
        
        return False


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

TEMPORAL_TOOLS = [
    {
        "name": "detect_screen_changes",
        "description": "Compare current screen to previous state and describe what changed.",
        "parameters": {
            "type": "object",
            "properties": {
                "threshold": {
                    "type": "integer",
                    "description": "Pixel difference threshold (0-255)",
                    "default": 30
                }
            },
            "required": []
        }
    },
    {
        "name": "is_screen_loading",
        "description": "Check if the screen is showing a loading state (spinner, progress bar, skeleton).",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "wait_for_stability",
        "description": "Wait until the screen stops changing (animations complete, loading finished).",
        "parameters": {
            "type": "object",
            "properties": {
                "timeout_seconds": {
                    "type": "number",
                    "description": "Maximum time to wait",
                    "default": 10
                },
                "stability_duration_ms": {
                    "type": "integer",
                    "description": "How long screen must be stable (ms)",
                    "default": 1000
                }
            },
            "required": []
        }
    },
    {
        "name": "detect_animation",
        "description": "Detect if an animation is currently playing (spinner, fade, slide, etc).",
        "parameters": {
            "type": "object",
            "properties": {
                "duration_ms": {
                    "type": "integer",
                    "description": "How long to observe for animation",
                    "default": 1000
                }
            },
            "required": []
        }
    },
    {
        "name": "detect_transition",
        "description": "Detect what type of screen transition occurred (navigation, modal, menu, etc).",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "start_workflow_recording",
        "description": "Start recording a workflow for learning user actions.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name for this workflow"
                }
            },
            "required": ["name"]
        }
    },
    {
        "name": "stop_workflow_recording",
        "description": "Stop recording and save the workflow.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "analyze_screen_recording",
        "description": "Analyze a screen recording video to understand what actions were performed.",
        "parameters": {
            "type": "object",
            "properties": {
                "video_path": {
                    "type": "string",
                    "description": "Path to the video file"
                },
                "start_time_s": {
                    "type": "number",
                    "description": "Start time in seconds",
                    "default": 0
                }
            },
            "required": ["video_path"]
        }
    },
    {
        "name": "track_element_motion",
        "description": "Track the movement of a specific element over time.",
        "parameters": {
            "type": "object",
            "properties": {
                "element": {
                    "type": "string",
                    "description": "Element to track"
                },
                "duration_ms": {
                    "type": "integer",
                    "description": "How long to track",
                    "default": 2000
                }
            },
            "required": ["element"]
        }
    },
    {
        "name": "get_motion_regions",
        "description": "Detect which regions of the screen have motion/changes.",
        "parameters": {
            "type": "object",
            "properties": {
                "duration_ms": {
                    "type": "integer",
                    "description": "Observation duration",
                    "default": 1000
                }
            },
            "required": []
        }
    },
]


def get_temporal_tool_definitions() -> List[Dict]:
    """Get temporal analysis tool definitions"""
    return TEMPORAL_TOOLS


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_frame_analyzer: Optional[FrameAnalyzer] = None
_animation_detector: Optional[AnimationDetector] = None
_transition_detector: Optional[TransitionDetector] = None
_workflow_recorder: Optional[WorkflowRecorder] = None
_stability_detector: Optional[StabilityDetector] = None


def get_frame_analyzer() -> FrameAnalyzer:
    global _frame_analyzer
    if _frame_analyzer is None:
        _frame_analyzer = FrameAnalyzer()
    return _frame_analyzer


def get_animation_detector() -> AnimationDetector:
    global _animation_detector
    if _animation_detector is None:
        _animation_detector = AnimationDetector()
    return _animation_detector


def get_transition_detector() -> TransitionDetector:
    global _transition_detector
    if _transition_detector is None:
        _transition_detector = TransitionDetector()
    return _transition_detector


def get_workflow_recorder() -> WorkflowRecorder:
    global _workflow_recorder
    if _workflow_recorder is None:
        _workflow_recorder = WorkflowRecorder()
    return _workflow_recorder


def get_stability_detector() -> StabilityDetector:
    global _stability_detector
    if _stability_detector is None:
        _stability_detector = StabilityDetector()
    return _stability_detector


# Quick access functions
def compare_frames(a: Image.Image, b: Image.Image) -> FrameDiff:
    """Quick frame comparison"""
    return get_frame_analyzer().compare(a, b)


def is_loading() -> LoadingState:
    """Check if screen is loading"""
    from ..tools.implementations import _capture_screen
    return get_animation_detector().detect_loading_state(_capture_screen())


def wait_stable(timeout: float = 10.0) -> bool:
    """Wait for stability"""
    return get_stability_detector().wait_for_stability(timeout)


def start_recording(name: str):
    """Start workflow recording"""
    get_workflow_recorder().start(name)


def stop_recording() -> Optional[Workflow]:
    """Stop recording"""
    return get_workflow_recorder().stop()
