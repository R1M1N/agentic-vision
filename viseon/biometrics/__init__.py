"""
Face & Biometrics Module

Advanced face detection, recognition, and biometric analysis.
Integrates RetinaFace (detection) and ArcFace (recognition) via InsightFace.
"""

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class FaceLandmarks:
    """5-point or 68-point face landmarks"""
    points: np.ndarray  # Shape (N, 2)
    
    @property
    def left_eye(self) -> np.ndarray:
        return self.points[0] if len(self.points) == 5 else np.mean(self.points[36:42], axis=0)

    @property
    def right_eye(self) -> np.ndarray:
        return self.points[1] if len(self.points) == 5 else np.mean(self.points[42:48], axis=0)

    @property
    def nose(self) -> np.ndarray:
        return self.points[2] if len(self.points) == 5 else self.points[30]

    @property
    def mouth_left(self) -> np.ndarray:
        return self.points[3] if len(self.points) == 5 else self.points[48]

    @property
    def mouth_right(self) -> np.ndarray:
        return self.points[4] if len(self.points) == 5 else self.points[54]


@dataclass
class BiometricAttributes:
    """Estimated biometric attributes"""
    age: int
    gender: str  # 'M' or 'F'
    gender_confidence: float
    emotion: str = "unknown"
    emotion_confidence: float = 0.0
    gaze_vector: Optional[np.ndarray] = None  # (pitch, yaw, roll)


@dataclass
class DetectedFace:
    """A detected face with optional recognition and attributes"""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    score: float
    landmarks: FaceLandmarks
    embedding: Optional[np.ndarray] = None  # ArcFace detection
    attributes: Optional[BiometricAttributes] = None
    identity: Optional[str] = None
    
    @property
    def area(self) -> int:
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])
    
    def to_dict(self) -> Dict[str, Any]:
        d = {
            "bbox": self.bbox,
            "score": round(self.score, 3),
            "identity": self.identity or "unknown"
        }
        if self.attributes:
            d.update({
                "age": self.attributes.age,
                "gender": self.attributes.gender,
                "emotion": self.attributes.emotion,
            })
        return d


# =============================================================================
# FACE ANALYZER
# =============================================================================

class BiometricAnalyzer:
    """
    Main entry point for Face & Biometrics.
    Uses InsightFace (RetinaFace + ArcFace) for SOTA performance.
    """
    
    def __init__(self, device: str = "auto"):
        self.device = device
        self._app = None
        self._loaded = False
        self._known_faces: Dict[str, np.ndarray] = {}  # name -> embedding
        
    def load(self):
        """Load InsightFace models"""
        if self._loaded: return
        
        try:
            import insightface
            from insightface.app import FaceAnalysis
            
            # Initialize with standard models (buffalo_l is usually RetinaFace + ArcFace + Attributes)
            # Falls back to standard providers (CUDA if available, else CPU)
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self._app = FaceAnalysis(name='buffalo_l', providers=providers)
            
            # Prepare models (ctx_id=0 for GPU 0, -1 for CPU)
            ctx_id = 0 if self.device != "cpu" else -1
            self._app.prepare(ctx_id=ctx_id, det_size=(640, 640))
            
            self._loaded = True
            logger.info("InsightFace models loaded successfully")
            
        except ImportError:
            logger.error("insightface not installed. Please run: pip install insightface onnxruntime-gpu")
            raise ImportError("Biometrics require 'insightface' and 'onnxruntime'")
        except Exception as e:
            logger.error(f"Failed to load InsightFace: {e}")
            raise

    def analyze(self, image: Union[Image.Image, np.ndarray, str]) -> List[DetectedFace]:
        """
        Detect and analyze faces in an image.
        Returns faces with embeddings, age, gender, and landmarks.
        """
        self.load()
        
        # Convert to BGR numpy array for OpenCV/InsightFace
        if isinstance(image, (str, Path)):
            img_arr = cv2.imread(str(image))
        elif isinstance(image, Image.Image):
            img_arr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            img_arr = image
            
        if img_arr is None:
            return []
            
        # Inference
        faces = self._app.get(img_arr)
        
        results = []
        for face in faces:
            # InsightFace face object has: bbox, kps, det_score, embedding, gender, age
            
            # Estimate Gaze (Head Pose) from landmarks
            # Simple heuristic or PnP can be used here. 
            # InsightFace often estimates pose too.
            pose = getattr(face, 'pose', None)
            
            # Map attributes
            attrs = BiometricAttributes(
                age=int(face.age),
                gender='M' if face.gender == 1 else 'F',
                gender_confidence=1.0, # InsightFace returns hard label usually
                # Buffalo_l doesn't always have emotion, requires specific model
                emotion="unknown", 
                gaze_vector=np.array(pose) if pose is not None else None
            )
            
            # Create object
            detected = DetectedFace(
                bbox=tuple(map(int, face.bbox)),
                score=float(face.det_score),
                landmarks=FaceLandmarks(face.kps),
                embedding=face.embedding,
                attributes=attrs,
                identity=self._recognize(face.embedding)
            )
            results.append(detected)
            
        return results

    def _recognize(self, embedding: np.ndarray, threshold: float = 0.5) -> Optional[str]:
        """Match embedding against known faces"""
        if embedding is None: return None
        
        best_name = None
        max_sim = -1.0
        
        for name, known_emb in self._known_faces.items():
            # Cosine similarity
            sim = np.dot(embedding, known_emb) / (np.linalg.norm(embedding) * np.linalg.norm(known_emb))
            if sim > max_sim:
                max_sim = sim
                best_name = name
                
        if max_sim > threshold:
            return best_name
        return None

    def register_face(self, image: Union[Image.Image, np.ndarray], name: str) -> bool:
        """Register a new face identity"""
        faces = self.analyze(image)
        if not faces:
            return False
            
        # Pick the largest face
        main_face = max(faces, key=lambda f: f.area)
        if main_face.embedding is not None:
            self._known_faces[name] = main_face.embedding
            return True
        return False
        
    def estimate_gaze_direction(self, landmarks: np.ndarray) -> str:
        """
        Estimate rough gaze direction from 5 landmarks.
        Returns: 'center', 'left', 'right', 'up', 'down'
        """
        # Simple heuristic: compare nose position relative to eyes
        # (Not precise gaze, but head orientation)
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        nose = landmarks[2]
        
        eye_center = (left_eye + right_eye) / 2
        # Vector from eye center to nose
        vec = nose - eye_center
        
        # This needs calibration, but roughly:
        if vec[0] > 10: return "right"
        if vec[0] < -10: return "left"
        return "center"


# =============================================================================
# TOOLS
# =============================================================================

BIOMETRIC_TOOLS = [
    {
        "name": "detect_faces",
        "description": "Detect faces and analyze attributes (age, gender, landmarks).",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "recognize_face",
        "description": "Identify a person in the image. Requires prior registration.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "register_identity",
        "description": "Register a person's face for future recognition.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the person"}
            },
            "required": ["name"]
        }
    },
    {
        "name": "estimate_gaze",
        "description": "Estimate where people in the image are looking.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]

def get_biometric_tool_definitions() -> List[Dict]:
    return BIOMETRIC_TOOLS

# =============================================================================
# SINGLETON
# =============================================================================

_analyzer: Optional[BiometricAnalyzer] = None

def get_analyzer() -> BiometricAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = BiometricAnalyzer()
    return _analyzer

def detect_faces(image: Any) -> List[Dict]:
    analyzer = get_analyzer()
    faces = analyzer.analyze(image)
    return [f.to_dict() for f in faces]

def register_identity(image: Any, name: str) -> str:
    analyzer = get_analyzer()
    success = analyzer.register_face(image, name)
    return f"Successfully registered {name}" if success else "No face found"
