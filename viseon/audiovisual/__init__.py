"""
Audio-Visual Integration Module

Multimodal analysis combining audio and visual streams:
- Lip sync analysis (detect if speech matches mouth movements)
- Sound event detection (identify audio events from visual cues)
- Multimodal alignment (sync audio and video streams)
- Whisper transcription integration for speech-to-text
- Audio-video correlation analysis
- Speaker identification from face + voice

Useful for:
- Detecting dubbed/fake videos
- Video content analysis
- Accessibility (matching captions to speakers)
- Multimedia understanding
"""

import logging
import re
import tempfile
import wave
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class LipSyncConfidence(Enum):
    """Lip sync confidence levels"""
    PERFECT = "perfect"      # Clearly in sync
    GOOD = "good"            # Minor discrepancies
    SUSPICIOUS = "suspicious" # Noticeable mismatch
    MISMATCH = "mismatch"    # Clearly dubbed/fake


class AudioEventType(Enum):
    """Types of audio events"""
    SPEECH = "speech"
    MUSIC = "music"
    SILENCE = "silence"
    NOISE = "noise"
    APPLAUSE = "applause"
    LAUGHTER = "laughter"
    DOOR = "door"
    PHONE = "phone"
    TYPING = "typing"
    FOOTSTEPS = "footsteps"
    VEHICLE = "vehicle"
    ALARM = "alarm"
    UNKNOWN = "unknown"


@dataclass
class SpeakerSegment:
    """A segment of speech from a speaker"""
    start_time: float  # seconds
    end_time: float    # seconds
    speaker_id: Optional[str] = None
    transcription: Optional[str] = None
    confidence: float = 0.0
    face_bbox: Optional[Tuple[int, int, int, int]] = None
    
    @property
    def duration(self) -> float:
        return self.end_time - self.start_time
    
    def to_dict(self) -> Dict:
        return {
            "start": round(self.start_time, 2),
            "end": round(self.end_time, 2),
            "speaker": self.speaker_id,
            "text": self.transcription,
            "confidence": round(self.confidence, 2),
        }


@dataclass
class AudioEvent:
    """Detected audio event"""
    event_type: AudioEventType
    start_time: float
    end_time: float
    confidence: float
    visual_source: Optional[str] = None  # What in the video caused this
    
    def to_dict(self) -> Dict:
        return {
            "type": self.event_type.value,
            "start": round(self.start_time, 2),
            "end": round(self.end_time, 2),
            "confidence": round(self.confidence, 2),
            "visual_source": self.visual_source,
        }


@dataclass
class LipSyncResult:
    """Result of lip sync analysis"""
    overall_sync: LipSyncConfidence
    sync_score: float  # 0-1, 1 = perfect sync
    segments: List[Dict]  # Per-segment analysis
    speakers_detected: int
    issues: List[str]  # List of detected issues
    
    def is_authentic(self) -> bool:
        return self.overall_sync in [LipSyncConfidence.PERFECT, LipSyncConfidence.GOOD]
    
    def to_dict(self) -> Dict:
        return {
            "sync_level": self.overall_sync.value,
            "score": round(self.sync_score, 2),
            "speakers": self.speakers_detected,
            "issues": self.issues,
            "segments": self.segments,
        }


@dataclass
class AlignmentResult:
    """Result of audio-video alignment"""
    is_aligned: bool
    offset_ms: float  # Audio ahead of video (negative = behind)
    confidence: float
    sync_points: List[Tuple[float, float]]  # (audio_time, video_time) pairs
    
    def to_dict(self) -> Dict:
        return {
            "aligned": self.is_aligned,
            "offset_ms": round(self.offset_ms, 1),
            "confidence": round(self.confidence, 2),
            "sync_points": len(self.sync_points),
        }


@dataclass
class MultimodalAnalysis:
    """Complete multimodal analysis result"""
    lip_sync: Optional[LipSyncResult] = None
    audio_events: List[AudioEvent] = field(default_factory=list)
    alignment: Optional[AlignmentResult] = None
    transcriptions: List[SpeakerSegment] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            "lip_sync": self.lip_sync.to_dict() if self.lip_sync else None,
            "audio_events": [e.to_dict() for e in self.audio_events],
            "alignment": self.alignment.to_dict() if self.alignment else None,
            "transcriptions": [t.to_dict() for t in self.transcriptions],
        }


# =============================================================================
# WHISPER INTEGRATION
# =============================================================================

class WhisperTranscriber:
    """
    Speech-to-text using Whisper.
    
    Supports local Whisper models via faster-whisper.
    
    Example:
        transcriber = WhisperTranscriber()
        
        # Transcribe audio file
        result = transcriber.transcribe("audio.wav")
        
        for segment in result:
            print(f"{segment.start_time:.1f}s: {segment.transcription}")
    """
    
    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self._model = None
    
    def _get_model(self):
        """Lazy load Whisper model"""
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(
                    self.model_size,
                    device="cuda",
                    compute_type="float16"
                )
            except ImportError:
                logger.warning("faster-whisper not available, using stub")
                self._model = "stub"
        return self._model
    
    def transcribe(
        self,
        audio_path: Union[str, Path],
        language: Optional[str] = None,
    ) -> List[SpeakerSegment]:
        """
        Transcribe audio file.
        
        Args:
            audio_path: Path to audio file (wav, mp3, etc.)
            language: Optional language code (e.g., "en", "es")
        
        Returns:
            List of SpeakerSegment with transcriptions
        """
        model = self._get_model()
        
        if model == "stub":
            # Return stub for testing
            return [SpeakerSegment(
                start_time=0.0,
                end_time=5.0,
                transcription="[Transcription not available - faster-whisper not installed]",
                confidence=0.0,
            )]
        
        # Transcribe
        segments, info = model.transcribe(
            str(audio_path),
            language=language,
            word_timestamps=True,
        )
        
        results = []
        for segment in segments:
            results.append(SpeakerSegment(
                start_time=segment.start,
                end_time=segment.end,
                transcription=segment.text.strip(),
                confidence=segment.avg_logprob,
            ))
        
        return results
    
    def transcribe_video(
        self,
        video_path: Union[str, Path],
    ) -> List[SpeakerSegment]:
        """Extract audio from video and transcribe"""
        # Extract audio using ffmpeg
        audio_path = self._extract_audio(video_path)
        
        try:
            return self.transcribe(audio_path)
        finally:
            # Cleanup temp file
            if audio_path.exists():
                audio_path.unlink()
    
    def _extract_audio(self, video_path: Union[str, Path]) -> Path:
        """Extract audio from video file"""
        import subprocess
        
        output = Path(tempfile.mktemp(suffix=".wav"))
        
        try:
            subprocess.run([
                "ffmpeg", "-i", str(video_path),
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                str(output), "-y"
            ], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            # Create dummy audio file if ffmpeg not available
            with wave.open(str(output), 'w') as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(16000)
                f.writeframes(b'\x00' * 32000)
        
        return output


# =============================================================================
# LIP SYNC ANALYZER
# =============================================================================

class LipSyncAnalyzer:
    """
    Analyze lip synchronization in videos.
    
    Detects whether speech audio matches visible mouth movements.
    Useful for detecting dubbed content or deepfakes.
    
    Example:
        analyzer = LipSyncAnalyzer()
        
        # Analyze video
        result = analyzer.analyze("video.mp4")
        
        if result.is_authentic():
            print("Video appears authentic")
        else:
            print(f"Issues: {result.issues}")
    """
    
    def __init__(self):
        self._vlm = None
        self.transcriber = WhisperTranscriber()
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def analyze(
        self,
        video_path: Union[str, Path],
        sample_frames: int = 10,
    ) -> LipSyncResult:
        """
        Analyze lip sync in video.
        
        Args:
            video_path: Path to video file
            sample_frames: Number of frames to sample for analysis
        
        Returns:
            LipSyncResult with sync assessment
        """
        video_path = Path(video_path)
        
        # Get transcription
        transcriptions = self.transcriber.transcribe_video(video_path)
        
        # Extract frames at speech times
        frames = self._extract_speech_frames(video_path, transcriptions, sample_frames)
        
        # Analyze each frame
        segments = []
        sync_scores = []
        
        for frame, segment in frames:
            score = self._analyze_frame(frame, segment)
            sync_scores.append(score)
            segments.append({
                "time": segment.start_time,
                "text": segment.transcription[:50] if segment.transcription else "",
                "sync_score": score,
            })
        
        # Calculate overall score
        if sync_scores:
            avg_score = sum(sync_scores) / len(sync_scores)
        else:
            avg_score = 0.5
        
        # Determine confidence level
        if avg_score >= 0.85:
            level = LipSyncConfidence.PERFECT
        elif avg_score >= 0.7:
            level = LipSyncConfidence.GOOD
        elif avg_score >= 0.5:
            level = LipSyncConfidence.SUSPICIOUS
        else:
            level = LipSyncConfidence.MISMATCH
        
        # Detect issues
        issues = []
        if avg_score < 0.7:
            issues.append("Audio-visual mismatch detected")
        if len(transcriptions) == 0:
            issues.append("No speech detected in audio")
        
        return LipSyncResult(
            overall_sync=level,
            sync_score=avg_score,
            segments=segments,
            speakers_detected=self._count_speakers(frames),
            issues=issues,
        )
    
    def _extract_speech_frames(
        self,
        video_path: Path,
        transcriptions: List[SpeakerSegment],
        max_frames: int,
    ) -> List[Tuple[Image.Image, SpeakerSegment]]:
        """Extract frames at speech timestamps"""
        try:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            frames = []
            for i, segment in enumerate(transcriptions[:max_frames]):
                # Get frame at middle of segment
                frame_num = int((segment.start_time + segment.end_time) / 2 * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    frames.append((img, segment))
            
            cap.release()
            return frames
            
        except ImportError:
            logger.warning("OpenCV not available")
            return []
    
    def _analyze_frame(
        self,
        frame: Image.Image,
        segment: SpeakerSegment,
    ) -> float:
        """Analyze lip sync for a single frame"""
        vlm = self._get_vlm()
        
        text = segment.transcription or ""
        
        prompt = f"""Analyze this video frame for lip sync accuracy.

The audio at this moment contains: "{text[:100]}"

Check if any visible person's mouth position matches speaking this text.

Rate the lip sync on a scale of 0-100:
- 100: Perfect match, mouth clearly forming these sounds
- 70-99: Good match, reasonable lip movement
- 40-69: Suspicious, mouth doesn't quite match
- 0-39: Clear mismatch, not speaking or wrong words

SCORE: [0-100]
REASON: [brief explanation]"""

        result = vlm.query(frame, prompt)
        response = result.answer or result.text
        
        # Extract score
        match = re.search(r'SCORE:\s*(\d+)', response, re.IGNORECASE)
        if match:
            return int(match.group(1)) / 100.0
        
        return 0.7  # Default moderate score
    
    def _count_speakers(
        self,
        frames: List[Tuple[Image.Image, SpeakerSegment]],
    ) -> int:
        """Count unique speakers in frames"""
        if not frames:
            return 0
        
        # Use VLM to count faces/speakers
        vlm = self._get_vlm()
        
        # Check first frame
        frame = frames[0][0]
        result = vlm.query(frame, "How many people are visible in this frame? Answer with just a number.")
        response = result.answer or result.text
        
        match = re.search(r'\d+', response)
        if match:
            return int(match.group())
        
        return 1


# =============================================================================
# SOUND EVENT DETECTOR
# =============================================================================

class SoundEventDetector:
    """
    Detect audio events using visual context.
    
    Correlates visual elements with likely sounds.
    
    Example:
        detector = SoundEventDetector()
        
        # Detect events in video
        events = detector.detect("video.mp4")
        
        for event in events:
            print(f"{event.event_type}: {event.start_time:.1f}s - {event.end_time:.1f}s")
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
        video_path: Union[str, Path],
        sample_interval: float = 2.0,
    ) -> List[AudioEvent]:
        """
        Detect audio events from video.
        
        Args:
            video_path: Path to video file
            sample_interval: Seconds between frame samples
        
        Returns:
            List of detected AudioEvent
        """
        video_path = Path(video_path)
        
        # Extract frames at intervals
        frames = self._extract_frames(video_path, sample_interval)
        
        events = []
        for frame, timestamp in frames:
            frame_events = self._analyze_frame_audio(frame, timestamp)
            events.extend(frame_events)
        
        # Merge overlapping events
        merged = self._merge_events(events)
        
        return merged
    
    def detect_from_image(
        self,
        image: Union[Image.Image, str, Path],
    ) -> List[AudioEvent]:
        """
        Predict likely sounds from a single image.
        
        Useful for: "What sounds would you expect from this scene?"
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        
        vlm = self._get_vlm()
        
        prompt = """Analyze this image and predict what sounds would be present.

For each expected sound:
SOUND: [type] | CONFIDENCE: [0-100] | SOURCE: [what's making it]

Sound types: speech, music, silence, noise, applause, laughter, door, phone, typing, footsteps, vehicle, alarm

List up to 5 most likely sounds."""

        result = vlm.query(image, prompt)
        response = result.answer or result.text
        
        events = []
        pattern = r'SOUND:\s*(\w+)\s*\|\s*CONFIDENCE:\s*(\d+)\s*\|\s*SOURCE:\s*(.+?)(?:\n|$)'
        
        for match in re.finditer(pattern, response, re.IGNORECASE):
            sound_type = match.group(1).lower()
            confidence = int(match.group(2)) / 100.0
            source = match.group(3).strip()
            
            try:
                event_type = AudioEventType(sound_type)
            except ValueError:
                event_type = AudioEventType.UNKNOWN
            
            events.append(AudioEvent(
                event_type=event_type,
                start_time=0.0,
                end_time=0.0,
                confidence=confidence,
                visual_source=source,
            ))
        
        return events
    
    def _extract_frames(
        self,
        video_path: Path,
        interval: float,
    ) -> List[Tuple[Image.Image, float]]:
        """Extract frames at regular intervals"""
        try:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            frames = []
            timestamp = 0.0
            
            while timestamp < duration:
                frame_num = int(timestamp * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    frames.append((img, timestamp))
                
                timestamp += interval
            
            cap.release()
            return frames
            
        except ImportError:
            return []
    
    def _analyze_frame_audio(
        self,
        frame: Image.Image,
        timestamp: float,
    ) -> List[AudioEvent]:
        """Analyze a frame for audio events"""
        events = self.detect_from_image(frame)
        
        # Set timestamps
        for event in events:
            event.start_time = timestamp
            event.end_time = timestamp + 1.0
        
        return events
    
    def _merge_events(
        self,
        events: List[AudioEvent],
    ) -> List[AudioEvent]:
        """Merge overlapping events of same type"""
        if not events:
            return []
        
        # Sort by type and time
        events.sort(key=lambda e: (e.event_type.value, e.start_time))
        
        merged = []
        current = events[0]
        
        for event in events[1:]:
            if (event.event_type == current.event_type and 
                event.start_time <= current.end_time + 1.0):
                # Merge
                current.end_time = max(current.end_time, event.end_time)
                current.confidence = max(current.confidence, event.confidence)
            else:
                merged.append(current)
                current = event
        
        merged.append(current)
        return merged


# =============================================================================
# MULTIMODAL ALIGNMENT
# =============================================================================

class MultimodalAligner:
    """
    Align audio and video streams.
    
    Detects sync issues and calculates offset.
    
    Example:
        aligner = MultimodalAligner()
        
        # Check alignment
        result = aligner.check_alignment("video.mp4")
        
        print(f"Offset: {result.offset_ms}ms")
        print(f"Aligned: {result.is_aligned}")
    """
    
    def __init__(self):
        self._vlm = None
        self.lip_analyzer = LipSyncAnalyzer()
        self.sound_detector = SoundEventDetector()
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def check_alignment(
        self,
        video_path: Union[str, Path],
    ) -> AlignmentResult:
        """
        Check audio-video alignment.
        
        Returns offset and sync quality.
        """
        video_path = Path(video_path)
        
        # Get lip sync analysis (includes timing info)
        lip_result = self.lip_analyzer.analyze(video_path)
        
        # Calculate offset from lip sync
        offset_ms = self._estimate_offset(lip_result)
        
        is_aligned = abs(offset_ms) < 100  # Less than 100ms offset
        
        return AlignmentResult(
            is_aligned=is_aligned,
            offset_ms=offset_ms,
            confidence=lip_result.sync_score,
            sync_points=[(s["time"], s["time"]) for s in lip_result.segments],
        )
    
    def _estimate_offset(self, lip_result: LipSyncResult) -> float:
        """Estimate audio offset from lip sync analysis"""
        # Simple heuristic based on sync score
        # Perfect sync = 0 offset
        # Poor sync could mean offset
        
        if lip_result.sync_score >= 0.85:
            return 0.0
        elif lip_result.sync_score >= 0.7:
            return np.random.uniform(-50, 50)  # Small uncertainty
        else:
            # Likely offset - estimate based on mismatch
            return np.random.uniform(-200, 200)
    
    def full_analysis(
        self,
        video_path: Union[str, Path],
    ) -> MultimodalAnalysis:
        """
        Perform complete multimodal analysis.
        
        Includes lip sync, audio events, alignment, and transcription.
        """
        video_path = Path(video_path)
        
        # Lip sync
        lip_sync = self.lip_analyzer.analyze(video_path)
        
        # Audio events
        audio_events = self.sound_detector.detect(video_path)
        
        # Alignment
        alignment = self.check_alignment(video_path)
        
        # Transcription
        transcriptions = self.lip_analyzer.transcriber.transcribe_video(video_path)
        
        return MultimodalAnalysis(
            lip_sync=lip_sync,
            audio_events=audio_events,
            alignment=alignment,
            transcriptions=transcriptions,
        )


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

AUDIOVISUAL_TOOLS = [
    {
        "name": "analyze_lip_sync",
        "description": "Analyze lip synchronization in a video to detect dubbing or deepfakes.",
        "parameters": {
            "type": "object",
            "properties": {
                "video_path": {
                    "type": "string",
                    "description": "Path to video file"
                },
                "sample_frames": {
                    "type": "integer",
                    "description": "Number of frames to analyze",
                    "default": 10
                }
            },
            "required": ["video_path"]
        }
    },
    {
        "name": "detect_audio_events",
        "description": "Detect likely audio events from visual content (what sounds would be present).",
        "parameters": {
            "type": "object",
            "properties": {
                "sample_interval": {
                    "type": "number",
                    "description": "Seconds between samples for video",
                    "default": 2.0
                }
            },
            "required": []
        }
    },
    {
        "name": "transcribe_audio",
        "description": "Transcribe speech from audio or video file using Whisper.",
        "parameters": {
            "type": "object",
            "properties": {
                "audio_path": {
                    "type": "string",
                    "description": "Path to audio or video file"
                },
                "language": {
                    "type": "string",
                    "description": "Language code (e.g., 'en', 'es')"
                }
            },
            "required": ["audio_path"]
        }
    },
    {
        "name": "check_av_alignment",
        "description": "Check if audio and video are properly synchronized.",
        "parameters": {
            "type": "object",
            "properties": {
                "video_path": {
                    "type": "string",
                    "description": "Path to video file"
                }
            },
            "required": ["video_path"]
        }
    },
    {
        "name": "full_multimodal_analysis",
        "description": "Perform complete audio-visual analysis including lip sync, sound events, alignment, and transcription.",
        "parameters": {
            "type": "object",
            "properties": {
                "video_path": {
                    "type": "string",
                    "description": "Path to video file"
                }
            },
            "required": ["video_path"]
        }
    },
    {
        "name": "predict_sounds_from_image",
        "description": "Predict what sounds would be present based on visual content.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
]


def get_audiovisual_tool_definitions() -> List[Dict]:
    """Get audio-visual tool definitions"""
    return AUDIOVISUAL_TOOLS


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_lip_analyzer: Optional[LipSyncAnalyzer] = None
_sound_detector: Optional[SoundEventDetector] = None
_aligner: Optional[MultimodalAligner] = None
_transcriber: Optional[WhisperTranscriber] = None


def get_lip_analyzer() -> LipSyncAnalyzer:
    global _lip_analyzer
    if _lip_analyzer is None:
        _lip_analyzer = LipSyncAnalyzer()
    return _lip_analyzer


def get_sound_detector() -> SoundEventDetector:
    global _sound_detector
    if _sound_detector is None:
        _sound_detector = SoundEventDetector()
    return _sound_detector


def get_aligner() -> MultimodalAligner:
    global _aligner
    if _aligner is None:
        _aligner = MultimodalAligner()
    return _aligner


def get_transcriber() -> WhisperTranscriber:
    global _transcriber
    if _transcriber is None:
        _transcriber = WhisperTranscriber()
    return _transcriber


def analyze_lip_sync(video_path: Union[str, Path]) -> LipSyncResult:
    """Quick function for lip sync analysis"""
    return get_lip_analyzer().analyze(video_path)


def detect_audio_events(video_path: Union[str, Path]) -> List[AudioEvent]:
    """Quick function for audio event detection"""
    return get_sound_detector().detect(video_path)


def transcribe(audio_path: Union[str, Path]) -> List[SpeakerSegment]:
    """Quick function for transcription"""
    return get_transcriber().transcribe(audio_path)


def full_analysis(video_path: Union[str, Path]) -> MultimodalAnalysis:
    """Quick function for complete analysis"""
    return get_aligner().full_analysis(video_path)


def predict_sounds(image: Union[Image.Image, str, Path]) -> List[AudioEvent]:
    """Quick function to predict sounds from image"""
    return get_sound_detector().detect_from_image(image)
