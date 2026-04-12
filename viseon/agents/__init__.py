"""
Agentic Workflow Engine

Chain multiple vision models together in pipelines:
- Detect → Crop → OCR → VQA
- Detection → Classification → Filtering
- Multi-model ensemble pipelines

Features:
- Automatic VRAM management (load/unload between steps)
- Execution graphs for visualization
- Flexible agent composition
- Memory-efficient processing
"""

import gc
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

class AgentType(Enum):
    """Types of agents in the workflow"""
    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    CLASSIFICATION = "classification"
    OCR = "ocr"
    VQA = "vqa"
    CAPTION = "caption"
    FILTER = "filter"
    SPLIT = "split"
    JOIN = "join"
    NMS = "nms"
    TRANSFORM = "transform"
    CUSTOM = "custom"


@dataclass
class Detection:
    """
    Detection result compatible with overeasy/supervision style.
    
    Coordinates can be normalized [0,1] or absolute pixels.
    """
    xyxy: np.ndarray  # [N, 4] bounding boxes
    confidence: np.ndarray  # [N] confidence scores
    class_id: np.ndarray  # [N] class indices
    data: Dict[str, Any] = field(default_factory=dict)  # Extra data
    
    # Optional fields
    labels: Optional[List[str]] = None
    masks: Optional[np.ndarray] = None
    
    def __len__(self) -> int:
        return len(self.xyxy)
    
    def __getitem__(self, idx) -> "Detection":
        """Slice detections"""
        return Detection(
            xyxy=self.xyxy[idx] if len(self.xyxy) > 0 else self.xyxy,
            confidence=self.confidence[idx] if len(self.confidence) > 0 else self.confidence,
            class_id=self.class_id[idx] if len(self.class_id) > 0 else self.class_id,
            data={k: v[idx] if hasattr(v, '__getitem__') and not isinstance(v, str) else v 
                  for k, v in self.data.items()},
            labels=[self.labels[i] for i in (idx if hasattr(idx, '__iter__') else [idx])] if self.labels else None,
            masks=self.masks[idx] if self.masks is not None else None,
        )
    
    @classmethod
    def empty(cls) -> "Detection":
        return cls(
            xyxy=np.empty((0, 4)),
            confidence=np.empty(0),
            class_id=np.empty(0, dtype=int),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "xyxy": self.xyxy.tolist(),
            "confidence": self.confidence.tolist(),
            "class_id": self.class_id.tolist(),
            "labels": self.labels,
            "data": self.data,
        }


@dataclass
class WorkflowResult:
    """Result from a complete workflow execution"""
    detections: Detection
    image: Optional[Image.Image] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    execution_time: float = 0.0
    agent_times: Dict[str, float] = field(default_factory=dict)
    
    def __repr__(self):
        return f"<WorkflowResult detections={len(self.detections)} time={self.execution_time:.2f}s>"


@dataclass
class ExecutionNode:
    """Node in execution graph for visualization"""
    agent_name: str
    agent_type: AgentType
    input_count: int
    output_count: int
    execution_time: float
    vram_used_mb: float


class ExecutionGraph:
    """Tracks workflow execution for visualization"""
    
    def __init__(self):
        self.nodes: List[ExecutionNode] = []
        self.edges: List[Tuple[int, int]] = []
    
    def add_node(self, node: ExecutionNode) -> int:
        idx = len(self.nodes)
        self.nodes.append(node)
        if idx > 0:
            self.edges.append((idx - 1, idx))
        return idx
    
    def to_mermaid(self) -> str:
        """Generate Mermaid diagram"""
        lines = ["graph TD"]
        for i, node in enumerate(self.nodes):
            label = f"{node.agent_name}\\n{node.input_count}→{node.output_count}"
            lines.append(f"    N{i}[\"{label}\"]")
        for src, dst in self.edges:
            lines.append(f"    N{src} --> N{dst}")
        return "\n".join(lines)
    
    def summary(self) -> str:
        """Text summary of execution"""
        lines = ["Execution Summary:"]
        total_time = sum(n.execution_time for n in self.nodes)
        for node in self.nodes:
            lines.append(f"  {node.agent_name}: {node.input_count}→{node.output_count} ({node.execution_time:.2f}s)")
        lines.append(f"Total: {total_time:.2f}s")
        return "\n".join(lines)


# =============================================================================
# VRAM MANAGEMENT
# =============================================================================

class VRAMManager:
    """
    Manages VRAM usage across workflow execution.
    
    Features:
    - Track loaded models
    - Auto-unload after agent step
    - Force garbage collection
    - Memory budgeting
    """
    
    def __init__(self, max_vram_gb: float = 12.0):
        self.max_vram_gb = max_vram_gb
        self._loaded_models: Dict[str, Any] = {}
        self._vram_usage: Dict[str, float] = {}
    
    def get_usage(self) -> float:
        """Get current VRAM usage in GB"""
        try:
            import torch
            if torch.cuda.is_available():
                return torch.cuda.memory_allocated() / 1e9
        except:
            pass
        return sum(self._vram_usage.values())
    
    def register_model(self, name: str, model: Any, vram_gb: float):
        """Register a loaded model"""
        self._loaded_models[name] = model
        self._vram_usage[name] = vram_gb
        logger.debug(f"Registered model {name} ({vram_gb}GB)")
    
    def unload_model(self, name: str):
        """Unload a specific model"""
        if name in self._loaded_models:
            model = self._loaded_models.pop(name)
            if hasattr(model, 'unload'):
                model.unload()
            del model
            self._vram_usage.pop(name, None)
            self._force_cleanup()
            logger.debug(f"Unloaded model {name}")
    
    def unload_all(self):
        """Unload all models"""
        for name in list(self._loaded_models.keys()):
            self.unload_model(name)
    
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
    
    def cleanup_after_step(self, keep_models: Optional[List[str]] = None):
        """Cleanup after a workflow step"""
        keep = set(keep_models or [])
        for name in list(self._loaded_models.keys()):
            if name not in keep:
                self.unload_model(name)


# Global VRAM manager
_vram_manager = VRAMManager()


def get_vram_manager() -> VRAMManager:
    return _vram_manager


# =============================================================================
# BASE AGENT CLASS
# =============================================================================

class Agent(ABC):
    """
    Base class for all workflow agents.
    
    Each agent:
    - Processes input (image + detections)
    - Produces output (modified detections)
    - Manages its own model loading/unloading
    """
    
    agent_type: AgentType = AgentType.CUSTOM
    
    def __init__(
        self,
        name: Optional[str] = None,
        auto_unload: bool = True,
    ):
        self.name = name or self.__class__.__name__
        self.auto_unload = auto_unload
        self._model = None
        self._loaded = False
    
    @abstractmethod
    def process(
        self,
        image: Image.Image,
        detections: Detection,
    ) -> Detection:
        """Process image and detections, return updated detections"""
        pass
    
    def load_model(self):
        """Load model into memory"""
        pass
    
    def unload_model(self):
        """Unload model from memory"""
        if self._model is not None:
            if hasattr(self._model, 'unload'):
                self._model.unload()
            del self._model
            self._model = None
            self._loaded = False
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except:
                pass
    
    def __call__(
        self,
        image: Image.Image,
        detections: Detection,
    ) -> Detection:
        """Execute agent with auto unload"""
        try:
            self.load_model()
            result = self.process(image, detections)
            return result
        finally:
            if self.auto_unload:
                self.unload_model()
    
    def __repr__(self):
        return f"<{self.__class__.__name__} '{self.name}'>"


# =============================================================================
# WORKFLOW CLASS
# =============================================================================

class Workflow:
    """
    Chain agents together into a processing pipeline.
    
    Example:
        workflow = Workflow([
            BoundingBoxSelectAgent(classes=["person"]),
            SplitAgent(),
            OCRAgent(),
            JoinAgent(),
        ])
        
        result, graph = workflow.execute(image)
    """
    
    def __init__(
        self,
        agents: List[Agent],
        auto_unload_between_steps: bool = True,
        max_vram_gb: float = 12.0,
    ):
        self.agents = agents
        self.auto_unload_between_steps = auto_unload_between_steps
        self.vram_manager = VRAMManager(max_vram_gb)
    
    def execute(
        self,
        image: Union[Image.Image, np.ndarray, str],
        initial_detections: Optional[Detection] = None,
    ) -> Tuple[WorkflowResult, ExecutionGraph]:
        """
        Execute the workflow pipeline.
        
        Args:
            image: Input image
            initial_detections: Optional starting detections
            
        Returns:
            Tuple of (result, execution_graph)
        """
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Initialize
        detections = initial_detections or Detection.empty()
        graph = ExecutionGraph()
        agent_times = {}
        total_start = time.time()
        
        # Execute each agent
        for agent in self.agents:
            start_time = time.time()
            input_count = len(detections)
            
            try:
                detections = agent(image, detections)
            except Exception as e:
                logger.error(f"Agent {agent.name} failed: {e}")
                raise
            
            elapsed = time.time() - start_time
            agent_times[agent.name] = elapsed
            
            # Track execution
            graph.add_node(ExecutionNode(
                agent_name=agent.name,
                agent_type=agent.agent_type,
                input_count=input_count,
                output_count=len(detections),
                execution_time=elapsed,
                vram_used_mb=self.vram_manager.get_usage() * 1024,
            ))
            
            # Cleanup between steps
            if self.auto_unload_between_steps:
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except:
                    pass
            
            logger.info(f"{agent.name}: {input_count}→{len(detections)} ({elapsed:.2f}s)")
        
        total_time = time.time() - total_start
        
        return WorkflowResult(
            detections=detections,
            image=image,
            execution_time=total_time,
            agent_times=agent_times,
        ), graph
    
    def __repr__(self):
        agents_str = " → ".join(a.name for a in self.agents)
        return f"<Workflow [{agents_str}]>"


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_workflow(*agents: Agent, **kwargs) -> Workflow:
    """Create a workflow from agents"""
    return Workflow(list(agents), **kwargs)


def chain(*agents: Agent) -> Workflow:
    """Shorthand for create_workflow"""
    return Workflow(list(agents))


# =============================================================================
# EXPORTS
# =============================================================================

# Import all agent types for easy access
from .detection import (
    YOLODetectionAgent,
    Florence2DetectionAgent,
    Moondream3DetectionAgent,
    BoundingBoxSelectAgent,
)

from .ocr import (
    OCRAgent,
    TableOCRAgent,
    FormulaOCRAgent,
    DocumentOCRAgent,
)

from .vqa import (
    VQAAgent,
    CaptionAgent,
    ReasoningAgent,
)

from .utils import (
    SplitAgent,
    JoinAgent,
    NMSAgent,
    FilterAgent,
    ClassifyAgent,
    MapAgent,
    CropAgent,
)

from .gui import (
    GUIAgent,
    ScreenUnderstandAgent,
    ElementLocatorAgent,
)

from .pipelines import (
    detect_and_ocr,
    detect_and_caption,
    detect_and_classify,
    detect_vqa,
    document_analysis,
    table_extraction,
    gui_automation,
    find_and_click,
    full_scene_analysis,
    safety_inspection,
    WorkflowBuilder,
)

__all__ = [
    # Core
    "Detection",
    "WorkflowResult",
    "ExecutionGraph",
    "Agent",
    "AgentType",
    "Workflow",
    "VRAMManager",
    "get_vram_manager",
    "create_workflow",
    "chain",
    
    # Detection
    "YOLODetectionAgent",
    "Florence2DetectionAgent",
    "Moondream3DetectionAgent",
    "BoundingBoxSelectAgent",
    
    # OCR
    "OCRAgent",
    "TableOCRAgent",
    "FormulaOCRAgent",
    "DocumentOCRAgent",
    
    # VQA
    "VQAAgent",
    "CaptionAgent",
    "ReasoningAgent",
    
    # Utility
    "SplitAgent",
    "JoinAgent",
    "NMSAgent",
    "FilterAgent",
    "ClassifyAgent",
    "MapAgent",
    "CropAgent",
    
    # GUI
    "GUIAgent",
    "ScreenUnderstandAgent",
    "ElementLocatorAgent",
    
    # Pipelines
    "detect_and_ocr",
    "detect_and_caption",
    "detect_and_classify",
    "detect_vqa",
    "document_analysis",
    "table_extraction",
    "gui_automation",
    "find_and_click",
    "full_scene_analysis",
    "safety_inspection",
    "WorkflowBuilder",
]
