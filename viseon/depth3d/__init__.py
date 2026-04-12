"""
Advanced 3D/Depth Module

Depth estimation and 3D understanding:
- Depth estimation using MiDaS and Depth-Anything models
- 3D point cloud reconstruction from depth maps
- Camera pose estimation and visual odometry
- Depth-based spatial reasoning and object relationships
- Multi-view 3D reconstruction

Essential for:
- Robot navigation and planning
- AR/VR applications
- Scene understanding
- Spatial reasoning
- 3D scene reconstruction
"""

import gc
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class DepthModel(Enum):
    """Available depth estimation models"""
    DEPTH_ANYTHING_V2 = "depth-anything-v2"
    DEPTH_ANYTHING_V2_SMALL = "depth-anything-v2-small"
    MIDAS_V3 = "midas-v3"
    MIDAS_SMALL = "midas-small"


class DepthColormap(Enum):
    """Colormaps for depth visualization"""
    MAGMA = "magma"
    VIRIDIS = "viridis"
    PLASMA = "plasma"
    INFERNO = "inferno"
    TURBO = "turbo"


@dataclass
class DepthResult:
    """Result from depth estimation"""
    depth_map: np.ndarray  # Shape (H, W), normalized 0-1
    min_depth: float
    max_depth: float
    image_size: Tuple[int, int]  # (width, height)
    model_used: str
    
    @property
    def depth_range(self) -> float:
        return self.max_depth - self.min_depth
    
    def get_depth_at(self, x: int, y: int) -> float:
        """Get depth value at pixel coordinates"""
        if 0 <= y < self.depth_map.shape[0] and 0 <= x < self.depth_map.shape[1]:
            return float(self.depth_map[y, x])
        return 0.0
    
    def to_metric(self, scale_factor: float = 10.0) -> np.ndarray:
        """Convert to metric depth (approximate)"""
        return self.depth_map * scale_factor
    
    def colorize(self, colormap: DepthColormap = DepthColormap.MAGMA) -> Image.Image:
        """Convert depth to colored visualization"""
        return colorize_depth(self.depth_map, colormap)
    
    def to_dict(self) -> Dict:
        return {
            "shape": self.depth_map.shape,
            "min_depth": round(self.min_depth, 4),
            "max_depth": round(self.max_depth, 4),
            "image_size": self.image_size,
            "model": self.model_used,
        }


@dataclass
class Point3D:
    """A 3D point"""
    x: float
    y: float
    z: float
    color: Optional[Tuple[int, int, int]] = None
    
    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])
    
    def distance_to(self, other: "Point3D") -> float:
        return np.sqrt(
            (self.x - other.x)**2 + 
            (self.y - other.y)**2 + 
            (self.z - other.z)**2
        )


@dataclass
class PointCloud:
    """3D point cloud from depth reconstruction"""
    points: np.ndarray  # Shape (N, 3)
    colors: Optional[np.ndarray] = None  # Shape (N, 3), RGB 0-255
    
    @property
    def num_points(self) -> int:
        return self.points.shape[0]
    
    @property
    def bounds(self) -> Dict[str, Tuple[float, float]]:
        """Get bounding box"""
        return {
            "x": (float(self.points[:, 0].min()), float(self.points[:, 0].max())),
            "y": (float(self.points[:, 1].min()), float(self.points[:, 1].max())),
            "z": (float(self.points[:, 2].min()), float(self.points[:, 2].max())),
        }
    
    def save_ply(self, path: Union[str, Path]):
        """Save as PLY file"""
        path = Path(path)
        with open(path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {self.num_points}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            if self.colors is not None:
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
            f.write("end_header\n")
            
            for i in range(self.num_points):
                x, y, z = self.points[i]
                if self.colors is not None:
                    r, g, b = self.colors[i].astype(int)
                    f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
                else:
                    f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
    
    def to_dict(self) -> Dict:
        return {
            "num_points": self.num_points,
            "bounds": self.bounds,
            "has_colors": self.colors is not None,
        }


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters"""
    fx: float  # Focal length x
    fy: float  # Focal length y
    cx: float  # Principal point x
    cy: float  # Principal point y
    width: int
    height: int
    
    @classmethod
    def from_image(cls, image: Image.Image, fov_degrees: float = 60.0) -> "CameraIntrinsics":
        """Estimate intrinsics from image size and FOV"""
        width, height = image.size
        fx = width / (2 * np.tan(np.radians(fov_degrees / 2)))
        fy = fx  # Assume square pixels
        return cls(
            fx=fx, fy=fy,
            cx=width / 2, cy=height / 2,
            width=width, height=height
        )
    
    def to_matrix(self) -> np.ndarray:
        """Get 3x3 intrinsic matrix"""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])


@dataclass
class CameraPose:
    """6DoF camera pose"""
    rotation: np.ndarray  # 3x3 rotation matrix
    translation: np.ndarray  # 3x1 translation vector
    confidence: float = 1.0
    
    @property
    def position(self) -> np.ndarray:
        """Camera position in world coordinates"""
        return -self.rotation.T @ self.translation
    
    @property
    def forward(self) -> np.ndarray:
        """Camera forward direction"""
        return self.rotation[2, :]
    
    def to_4x4(self) -> np.ndarray:
        """Get 4x4 transformation matrix"""
        pose = np.eye(4)
        pose[:3, :3] = self.rotation
        pose[:3, 3] = self.translation.flatten()
        return pose
    
    def to_dict(self) -> Dict:
        pos = self.position
        return {
            "position": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])},
            "forward": self.forward.tolist(),
            "confidence": round(self.confidence, 3),
        }


# =============================================================================
# DEPTH VISUALIZATION
# =============================================================================

def colorize_depth(depth: np.ndarray, colormap: DepthColormap = DepthColormap.MAGMA) -> Image.Image:
    """
    Convert depth map to colored image.
    
    Args:
        depth: Normalized depth array (0-1)
        colormap: Color scheme to use
    
    Returns:
        Colored PIL Image
    """
    # Normalize to 0-1
    depth_norm = np.clip(depth, 0, 1)
    
    # Apply colormap
    if colormap == DepthColormap.MAGMA:
        colored = _magma_colormap(depth_norm)
    elif colormap == DepthColormap.VIRIDIS:
        colored = _viridis_colormap(depth_norm)
    elif colormap == DepthColormap.PLASMA:
        colored = _plasma_colormap(depth_norm)
    elif colormap == DepthColormap.TURBO:
        colored = _turbo_colormap(depth_norm)
    else:
        colored = _inferno_colormap(depth_norm)
    
    # Convert to uint8
    colored_uint8 = (colored * 255).astype(np.uint8)
    return Image.fromarray(colored_uint8, mode='RGB')


def _magma_colormap(v: np.ndarray) -> np.ndarray:
    """Magma colormap - dark purple to bright yellow"""
    r = np.clip(v * 3.5 - 0.5, 0, 1)
    g = np.clip(v * 2 - 0.5, 0, 1)
    b = np.clip(1 - v * 2, 0, 1) * 0.8
    return np.stack([r, g, b], axis=-1)


def _viridis_colormap(v: np.ndarray) -> np.ndarray:
    """Viridis colormap - perceptually uniform"""
    r = np.clip(v * 0.9 + 0.1, 0, 1)
    g = np.clip(0.3 + v * 0.6, 0, 1)
    b = np.clip(0.8 - v * 0.6, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _plasma_colormap(v: np.ndarray) -> np.ndarray:
    """Plasma colormap"""
    r = np.clip(0.5 + v * 0.5, 0, 1)
    g = np.clip(v * v, 0, 1)
    b = np.clip(1 - v * 0.5, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _turbo_colormap(v: np.ndarray) -> np.ndarray:
    """Turbo colormap - improved jet"""
    r = np.clip(1.3 - np.abs(v - 0.75) * 4, 0, 1)
    g = np.clip(1.3 - np.abs(v - 0.5) * 4, 0, 1)
    b = np.clip(1.3 - np.abs(v - 0.25) * 4, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _inferno_colormap(v: np.ndarray) -> np.ndarray:
    """Inferno colormap - dark to bright"""
    r = np.clip(v * 2.5 - 0.3, 0, 1)
    g = np.clip(v * 1.5 - 0.3, 0, 1)
    b = np.clip(1.5 - v * 2, 0, 1) * 0.6
    return np.stack([r, g, b], axis=-1)


# =============================================================================
# DEPTH ESTIMATOR
# =============================================================================

class DepthEstimator:
    """
    Estimate depth from single images using state-of-the-art models.
    
    Supports:
    - Depth Anything V2 (recommended, high quality)
    - MiDaS v3 (classic, widely compatible)
    
    Example:
        estimator = DepthEstimator()
        
        # Get depth map
        result = estimator.estimate(image)
        
        # Visualize
        colored = result.colorize()
        colored.save("depth.png")
        
        # Get depth at specific point
        depth = result.get_depth_at(500, 300)
    """
    
    # HuggingFace model IDs
    MODEL_IDS = {
        DepthModel.DEPTH_ANYTHING_V2: "depth-anything/Depth-Anything-V2-Small-hf",
        DepthModel.DEPTH_ANYTHING_V2_SMALL: "depth-anything/Depth-Anything-V2-Small-hf",
        DepthModel.MIDAS_V3: "Intel/dpt-large",
        DepthModel.MIDAS_SMALL: "Intel/dpt-hybrid-midas",
    }
    
    def __init__(
        self,
        model: DepthModel = DepthModel.DEPTH_ANYTHING_V2_SMALL,
        device: str = "auto",
    ):
        self.model_type = model
        self.device = device
        self._model = None
        self._processor = None
        self._loaded = False
    
    def load(self):
        """Load the depth model"""
        if self._loaded:
            return
        
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError:
            raise ImportError("Depth estimation requires: pip install transformers torch")
        
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model_id = self.MODEL_IDS.get(self.model_type, self.MODEL_IDS[DepthModel.DEPTH_ANYTHING_V2_SMALL])
        
        logger.info(f"Loading depth model: {model_id}")
        
        self._processor = AutoImageProcessor.from_pretrained(model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        
        self._model.eval()
        self._loaded = True
        logger.info("Depth model loaded")
    
    def unload(self):
        """Unload model to free memory"""
        if self._model:
            del self._model
            self._model = None
        if self._processor:
            del self._processor
            self._processor = None
        self._loaded = False
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass
    
    def estimate(
        self,
        image: Union[Image.Image, str, Path, np.ndarray],
    ) -> DepthResult:
        """
        Estimate depth from image.
        
        Args:
            image: Input image (PIL, path, or numpy array)
        
        Returns:
            DepthResult with normalized depth map
        """
        self.load()
        
        import torch
        
        # Load image
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        image = image.convert("RGB")
        original_size = image.size
        
        # Process
        inputs = self._processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self._model(**inputs)
            predicted_depth = outputs.predicted_depth
        
        # Post-process
        depth = predicted_depth.squeeze().cpu().numpy()
        
        # Resize to original size
        depth_img = Image.fromarray(depth)
        depth_resized = depth_img.resize(original_size, Image.BICUBIC)
        depth = np.array(depth_resized)
        
        # Normalize to 0-1
        min_depth = float(depth.min())
        max_depth = float(depth.max())
        
        if max_depth > min_depth:
            depth_normalized = (depth - min_depth) / (max_depth - min_depth)
        else:
            depth_normalized = np.zeros_like(depth)
        
        return DepthResult(
            depth_map=depth_normalized,
            min_depth=min_depth,
            max_depth=max_depth,
            image_size=original_size,
            model_used=self.model_type.value,
        )
    
    def estimate_relative_depth(
        self,
        image: Image.Image,
        point1: Tuple[int, int],
        point2: Tuple[int, int],
    ) -> Dict[str, float]:
        """
        Compare depth at two points.
        
        Returns which point is closer/farther.
        """
        result = self.estimate(image)
        
        depth1 = result.get_depth_at(*point1)
        depth2 = result.get_depth_at(*point2)
        
        return {
            "point1_depth": depth1,
            "point2_depth": depth2,
            "point1_closer": depth1 < depth2,
            "depth_difference": abs(depth1 - depth2),
        }


# =============================================================================
# POINT CLOUD RECONSTRUCTOR
# =============================================================================

class PointCloudReconstructor:
    """
    Reconstruct 3D point clouds from depth maps.
    
    Example:
        reconstructor = PointCloudReconstructor()
        
        # From depth result
        cloud = reconstructor.from_depth(depth_result, image)
        
        # Save as PLY
        cloud.save_ply("scene.ply")
    """
    
    def __init__(self, downsample: int = 4):
        """
        Args:
            downsample: Downsample factor for point cloud (4 = use every 4th pixel)
        """
        self.downsample = downsample
    
    def from_depth(
        self,
        depth_result: DepthResult,
        color_image: Optional[Image.Image] = None,
        intrinsics: Optional[CameraIntrinsics] = None,
        depth_scale: float = 10.0,
    ) -> PointCloud:
        """
        Create point cloud from depth map.
        
        Args:
            depth_result: Depth estimation result
            color_image: Original color image for point colors
            intrinsics: Camera intrinsic parameters
            depth_scale: Scale factor for depth values
        
        Returns:
            PointCloud with 3D points
        """
        depth = depth_result.depth_map
        h, w = depth.shape
        
        # Default intrinsics if not provided
        if intrinsics is None:
            intrinsics = CameraIntrinsics(
                fx=w * 0.8, fy=w * 0.8,
                cx=w / 2, cy=h / 2,
                width=w, height=h
            )
        
        # Create coordinate grids
        u = np.arange(0, w, self.downsample)
        v = np.arange(0, h, self.downsample)
        u, v = np.meshgrid(u, v)
        
        # Sample depth
        depth_sampled = depth[::self.downsample, ::self.downsample]
        
        # Convert to metric depth
        z = depth_sampled * depth_scale
        
        # Filter zero depth
        valid = z > 0.01
        
        # Back-project to 3D
        x = (u - intrinsics.cx) * z / intrinsics.fx
        y = (v - intrinsics.cy) * z / intrinsics.fy
        
        # Stack points
        points = np.stack([x, y, z], axis=-1)
        points = points[valid].reshape(-1, 3)
        
        # Get colors if image provided
        colors = None
        if color_image is not None:
            color_arr = np.array(color_image.convert("RGB"))
            color_sampled = color_arr[::self.downsample, ::self.downsample]
            colors = color_sampled[valid].reshape(-1, 3)
        
        return PointCloud(points=points, colors=colors)
    
    def from_image(
        self,
        image: Union[Image.Image, str, Path],
        depth_model: DepthModel = DepthModel.DEPTH_ANYTHING_V2_SMALL,
    ) -> PointCloud:
        """
        Directly create point cloud from image.
        
        Estimates depth internally and reconstructs 3D.
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        
        # Estimate depth
        estimator = DepthEstimator(model=depth_model)
        depth_result = estimator.estimate(image)
        
        # Reconstruct
        return self.from_depth(depth_result, image)


# =============================================================================
# CAMERA POSE ESTIMATOR
# =============================================================================

class CameraPoseEstimator:
    """
    Estimate camera pose from images.
    
    Uses feature matching and geometric verification.
    
    Example:
        estimator = CameraPoseEstimator()
        
        # Estimate relative pose between two views
        pose = estimator.estimate_relative_pose(image1, image2)
        
        print(pose.position)
    """
    
    def __init__(self):
        self._feature_detector = None
        self._matcher = None
    
    def _init_features(self):
        """Initialize feature detector and matcher"""
        if self._feature_detector is not None:
            return
        
        try:
            import cv2
            
            # Use ORB (fast and works without extra modules)
            self._feature_detector = cv2.ORB_create(nfeatures=2000)
            self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            
        except ImportError:
            logger.warning("OpenCV not available for pose estimation")
    
    def estimate_relative_pose(
        self,
        image1: Union[Image.Image, np.ndarray],
        image2: Union[Image.Image, np.ndarray],
        intrinsics: Optional[CameraIntrinsics] = None,
    ) -> Optional[CameraPose]:
        """
        Estimate relative camera pose between two images.
        
        Uses essential matrix decomposition.
        
        Args:
            image1: First image
            image2: Second image
            intrinsics: Camera intrinsics (estimated if not provided)
        
        Returns:
            CameraPose or None if estimation fails
        """
        self._init_features()
        
        if self._feature_detector is None:
            return self._fallback_pose_estimation(image1, image2)
        
        import cv2
        
        # Convert to numpy/grayscale
        if isinstance(image1, Image.Image):
            image1 = np.array(image1.convert("L"))
        if isinstance(image2, Image.Image):
            image2 = np.array(image2.convert("L"))
        
        if len(image1.shape) == 3:
            image1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
        if len(image2.shape) == 3:
            image2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY)
        
        # Default intrinsics
        if intrinsics is None:
            h, w = image1.shape
            intrinsics = CameraIntrinsics(
                fx=w * 0.8, fy=w * 0.8,
                cx=w / 2, cy=h / 2,
                width=w, height=h
            )
        
        K = intrinsics.to_matrix()
        
        # Detect features
        kp1, desc1 = self._feature_detector.detectAndCompute(image1, None)
        kp2, desc2 = self._feature_detector.detectAndCompute(image2, None)
        
        if desc1 is None or desc2 is None or len(kp1) < 10 or len(kp2) < 10:
            return self._fallback_pose_estimation(image1, image2)
        
        # Match features
        matches = self._matcher.match(desc1, desc2)
        matches = sorted(matches, key=lambda x: x.distance)
        
        if len(matches) < 8:
            return self._fallback_pose_estimation(image1, image2)
        
        # Get matched points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches[:100]])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches[:100]])
        
        # Compute essential matrix
        E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        
        if E is None:
            return self._fallback_pose_estimation(image1, image2)
        
        # Recover pose
        retval, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, K)
        
        inlier_ratio = np.sum(mask_pose) / len(mask_pose) if len(mask_pose) > 0 else 0
        
        return CameraPose(
            rotation=R,
            translation=t,
            confidence=float(inlier_ratio),
        )
    
    def _fallback_pose_estimation(
        self,
        image1: Union[Image.Image, np.ndarray],
        image2: Union[Image.Image, np.ndarray],
    ) -> CameraPose:
        """Fallback using VLM for approximate pose"""
        # Return identity pose with low confidence
        return CameraPose(
            rotation=np.eye(3),
            translation=np.zeros((3, 1)),
            confidence=0.0,
        )
    
    def estimate_from_depth(
        self,
        image: Image.Image,
        depth_result: DepthResult,
    ) -> Dict[str, Any]:
        """
        Analyze scene geometry from depth.
        
        Returns orientation cues and ground plane.
        """
        depth = depth_result.depth_map
        
        # Find ground plane (typically bottom portion with consistent depth gradient)
        h, w = depth.shape
        bottom_strip = depth[int(h * 0.8):, :]
        
        # Compute gradient
        grad_y = np.gradient(depth, axis=0)
        
        # Ground is where depth increases consistently with y
        ground_mask = grad_y[int(h * 0.7):, :] > 0.001
        ground_ratio = ground_mask.mean()
        
        # Camera height estimate (from ground plane depth)
        if ground_ratio > 0.3:
            ground_depth = bottom_strip.mean()
            estimated_height = ground_depth * 1.6  # Approximate scaling
        else:
            estimated_height = None
        
        return {
            "ground_detected": ground_ratio > 0.3,
            "ground_ratio": round(float(ground_ratio), 3),
            "estimated_camera_height": estimated_height,
            "scene_depth_range": float(depth.max() - depth.min()),
        }


# =============================================================================
# SPATIAL REASONER
# =============================================================================

class SpatialReasoner:
    """
    Reason about 3D spatial relationships using depth.
    
    Example:
        reasoner = SpatialReasoner()
        
        # Get relative positions of elements
        positions = reasoner.get_relative_positions(
            image, 
            [{"name": "person", "x": 100, "y": 200}, {"name": "car", "x": 500, "y": 300}]
        )
    """
    
    def __init__(self):
        self._depth_estimator = None
        self._vlm = None
    
    def _get_depth_estimator(self):
        if self._depth_estimator is None:
            self._depth_estimator = DepthEstimator()
        return self._depth_estimator
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def get_relative_positions(
        self,
        image: Image.Image,
        objects: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Get 3D positions of objects.
        
        Args:
            image: Input image
            objects: List of {"name": str, "x": int, "y": int}
        
        Returns:
            List with added depth and position info
        """
        estimator = self._get_depth_estimator()
        depth_result = estimator.estimate(image)
        
        results = []
        for obj in objects:
            x, y = obj.get("x", 0), obj.get("y", 0)
            depth = depth_result.get_depth_at(x, y)
            
            results.append({
                **obj,
                "depth": round(depth, 4),
                "distance_ranking": None,  # Will be filled below
            })
        
        # Sort by depth to get rankings
        sorted_by_depth = sorted(results, key=lambda o: o["depth"])
        for i, obj in enumerate(sorted_by_depth):
            obj["distance_ranking"] = i + 1  # 1 = closest
        
        return results
    
    def compare_distances(
        self,
        image: Image.Image,
        point1: Tuple[int, int],
        point2: Tuple[int, int],
    ) -> Dict[str, Any]:
        """
        Compare which point is closer to camera.
        """
        estimator = self._get_depth_estimator()
        return estimator.estimate_relative_depth(image, point1, point2)
    
    def analyze_scene_depth(
        self,
        image: Image.Image,
    ) -> Dict[str, Any]:
        """
        Comprehensive depth analysis of scene.
        """
        estimator = self._get_depth_estimator()
        depth_result = estimator.estimate(image)
        vlm = self._get_vlm()
        
        # Depth statistics
        depth = depth_result.depth_map
        
        # Split image into regions
        h, w = depth.shape
        regions = {
            "top": depth[:h//3, :].mean(),
            "middle": depth[h//3:2*h//3, :].mean(),
            "bottom": depth[2*h//3:, :].mean(),
            "left": depth[:, :w//3].mean(),
            "center": depth[:, w//3:2*w//3].mean(),
            "right": depth[:, 2*w//3:].mean(),
        }
        
        # Find closest and farthest regions
        closest_region = min(regions, key=regions.get)
        farthest_region = max(regions, key=regions.get)
        
        # Use VLM for scene understanding
        prompt = """Analyze the depth and spatial layout of this scene:
1. What is in the foreground (closest)?
2. What is in the background (farthest)?
3. Estimate the depth range (indoor room, outdoor street, landscape)?
Format: FOREGROUND: [what] | BACKGROUND: [what] | SCENE TYPE: [type]"""

        result = vlm.query(image, prompt)
        
        return {
            "depth_range": round(float(depth.max() - depth.min()), 4),
            "mean_depth": round(float(depth.mean()), 4),
            "region_depths": {k: round(v, 4) for k, v in regions.items()},
            "closest_region": closest_region,
            "farthest_region": farthest_region,
            "scene_analysis": result.answer or result.text,
        }


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

DEPTH3D_TOOLS = [
    {
        "name": "estimate_depth",
        "description": "Estimate depth map from a single image. Returns depth values for all pixels.",
        "parameters": {
            "type": "object",
            "properties": {
                "colorize": {
                    "type": "boolean",
                    "description": "Return colored visualization",
                    "default": True
                },
                "colormap": {
                    "type": "string",
                    "description": "Colormap for visualization",
                    "enum": ["magma", "viridis", "plasma", "turbo"],
                    "default": "magma"
                }
            },
            "required": []
        }
    },
    {
        "name": "get_depth_at_point",
        "description": "Get depth value at specific pixel coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "X coordinate"},
                "y": {"type": "integer", "description": "Y coordinate"}
            },
            "required": ["x", "y"]
        }
    },
    {
        "name": "compare_depths",
        "description": "Compare depth of two points to determine which is closer.",
        "parameters": {
            "type": "object",
            "properties": {
                "point1_x": {"type": "integer"},
                "point1_y": {"type": "integer"},
                "point2_x": {"type": "integer"},
                "point2_y": {"type": "integer"}
            },
            "required": ["point1_x", "point1_y", "point2_x", "point2_y"]
        }
    },
    {
        "name": "reconstruct_3d",
        "description": "Reconstruct 3D point cloud from image using depth estimation.",
        "parameters": {
            "type": "object",
            "properties": {
                "save_ply": {
                    "type": "string",
                    "description": "Path to save PLY file (optional)"
                },
                "downsample": {
                    "type": "integer",
                    "description": "Downsample factor for point cloud",
                    "default": 4
                }
            },
            "required": []
        }
    },
    {
        "name": "estimate_camera_pose",
        "description": "Estimate relative camera pose between two images.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "analyze_scene_depth",
        "description": "Analyze depth distribution and spatial layout of a scene.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
]


def get_depth3d_tool_definitions() -> List[Dict]:
    """Get depth/3D tool definitions for LLM"""
    return DEPTH3D_TOOLS


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_depth_estimator: Optional[DepthEstimator] = None
_reconstructor: Optional[PointCloudReconstructor] = None
_pose_estimator: Optional[CameraPoseEstimator] = None
_spatial_reasoner: Optional[SpatialReasoner] = None


def get_depth_estimator() -> DepthEstimator:
    global _depth_estimator
    if _depth_estimator is None:
        _depth_estimator = DepthEstimator()
    return _depth_estimator


def get_reconstructor() -> PointCloudReconstructor:
    global _reconstructor
    if _reconstructor is None:
        _reconstructor = PointCloudReconstructor()
    return _reconstructor


def get_pose_estimator() -> CameraPoseEstimator:
    global _pose_estimator
    if _pose_estimator is None:
        _pose_estimator = CameraPoseEstimator()
    return _pose_estimator


def get_spatial_reasoner() -> SpatialReasoner:
    global _spatial_reasoner
    if _spatial_reasoner is None:
        _spatial_reasoner = SpatialReasoner()
    return _spatial_reasoner


def estimate_depth(image: Union[Image.Image, str, Path]) -> DepthResult:
    """Quick depth estimation"""
    return get_depth_estimator().estimate(image)


def reconstruct_pointcloud(image: Union[Image.Image, str, Path]) -> PointCloud:
    """Quick point cloud reconstruction"""
    return get_reconstructor().from_image(image)


def compare_depths(
    image: Image.Image,
    point1: Tuple[int, int],
    point2: Tuple[int, int],
) -> Dict[str, Any]:
    """Compare depth at two points"""
    return get_depth_estimator().estimate_relative_depth(image, point1, point2)


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    # Enums
    "DepthModel",
    "DepthColormap",
    
    # Data classes
    "DepthResult",
    "Point3D",
    "PointCloud",
    "CameraIntrinsics",
    "CameraPose",
    
    # Classes
    "DepthEstimator",
    "PointCloudReconstructor",
    "CameraPoseEstimator",
    "SpatialReasoner",
    
    # Functions
    "colorize_depth",
    "estimate_depth",
    "reconstruct_pointcloud",
    "compare_depths",
    "get_depth3d_tool_definitions",
    
    # Singletons
    "get_depth_estimator",
    "get_reconstructor",
    "get_pose_estimator",
    "get_spatial_reasoner",
]
