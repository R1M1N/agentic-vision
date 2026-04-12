"""
Viseon - Vision Toolkit for Desktop AI Agents

Complete vision capabilities for autonomous desktop agents.
"""

__version__ = "0.3.0"

# Core VLM module
from . import vlm

# Vision tools for LLM calling
from . import tools

# Advanced modules
from . import memory
from . import detection
from . import segmentation  
from . import agent
from . import accessibility
from . import privacy
from . import displays
from . import temporal  # Temporal analysis
from . import reasoning  # Chain-of-thought reasoning
from . import automation  # Workflow automation
from . import profiler  # Performance profiling
from . import codegen  # Screenshot-to-code
from . import explainability  # Attention/saliency visualization
from . import audiovisual  # Audio-visual integration
from . import depth3d  # 3D/depth estimation
from . import biometrics  # Face recognition & biometrics
from . import actions  # Action recognition & video anomalies
from . import actions  # Action recognition & video anomalies
from . import reid  # Object re-identification
from . import semantic  # Universal/Semantic Segmentation
from . import agentic_interface  # High-level Agentic API layer

# Quick access to key components
from .tools import (
    VISION_TOOLS,
    get_tool_definitions,
    get_tool_names,
    format_for_openai,
    format_for_anthropic,
    VisionTools,
    ToolExecutor,
    VisionAssistant,
    execute_tool,
    create_vision_assistant,
)

from .memory import (
    ScreenStateRegistry,
    SemanticMemory,
    StateComparator,
    ScreenState,
    remember,
    recall,
    what_changed,
    what_changed,
    get_memory_tool_definitions,
)
from .memory.pe_av import get_pe_av_tool_definitions

from .detection import (
    GroundingDINO,
    GroundedBox,
    detect,
    ground,
    get_grounding_tool_definitions,
)

from .segmentation import (
    SAM2,
    SegmentMask,
    segment_at,
    segment_text,
    get_segmentation_tool_definitions,
)

from .agent import (
    AgentSupport,
    Observation,
    ActionResult,
    observe,
    verify,
    get_agent_tool_definitions,
)

from .accessibility import (
    AccessibilityBuilder,
    AccessibilityTree,
    UIElement,
    ElementRole,
    build_tree,
    get_accessibility_tool_definitions,
)

from .privacy import (
    PrivacyDetector,
    SensitiveRegion,
    SensitivityLevel,
    detect_sensitive,
    redact,
    get_privacy_tool_definitions,
)

from .displays import (
    DisplayManager,
    DisplayInfo,
    list_displays,
    capture_display,
    get_display_tool_definitions,
)

from .temporal import (
    FrameAnalyzer,
    AnimationDetector,
    TransitionDetector,
    WorkflowRecorder,
    VideoAnalyzer,
    MotionTracker,
    StabilityDetector,
    FrameDiff,
    AnimationEvent,
    TransitionEvent,
    Workflow,
    ChangeType,
    AnimationType,
    LoadingState,
    compare_frames,
    is_loading,
    wait_stable,
    start_recording,
    stop_recording,
    get_temporal_tool_definitions,
)

from .reasoning import (
    ChainOfThoughtReasoner,
    VisualHypothesisTester,
    UncertaintyQuantifier,
    ReasoningChain,
    ReasoningStep,
    Evidence,
    ConfidenceLevel,
    reason,
    test_hypothesis,
    quantify_uncertainty,
    get_reasoning_tool_definitions,
)

from .automation import (
    ActionRecorder,
    ScreenActionRecognizer,
    AutomationGenerator,
    WorkflowManager,
    RecordedAction,
    RecordedWorkflow,
    ActionType,
    ExportFormat,
    start_action_recording,
    stop_action_recording,
    record_click,
    record_type,
    generate_script,
    get_automation_tool_definitions,
)


def get_all_tool_definitions():
    """Get ALL vision tool definitions for LLM"""
    tools = []
    tools.extend(get_tool_definitions())
    tools.extend(get_memory_tool_definitions())
    tools.extend(get_pe_av_tool_definitions())
    
    from .biometrics import get_biometric_tool_definitions
    tools.extend(get_biometric_tool_definitions())
    
    tools.extend(get_grounding_tool_definitions())
    tools.extend(get_segmentation_tool_definitions())
    tools.extend(get_agent_tool_definitions())
    tools.extend(get_accessibility_tool_definitions())
    tools.extend(get_privacy_tool_definitions())
    tools.extend(get_display_tool_definitions())
    tools.extend(get_temporal_tool_definitions())
    
    from .actions import get_action_tool_definitions
    tools.extend(get_action_tool_definitions())
    
    tools.extend(get_reasoning_tool_definitions())
    tools.extend(get_automation_tool_definitions())  # NEW
    
    from .profiler import get_profiler_tool_definitions
    tools.extend(get_profiler_tool_definitions())
    
    from .codegen import get_codegen_tool_definitions
    tools.extend(get_codegen_tool_definitions())
    
    from .explainability import get_explainability_tool_definitions
    tools.extend(get_explainability_tool_definitions())
    
    from .audiovisual import get_audiovisual_tool_definitions
    tools.extend(get_audiovisual_tool_definitions())
    
    from .depth3d import get_depth3d_tool_definitions
    tools.extend(get_depth3d_tool_definitions())
    
    from .reid import get_reid_tool_definitions
    tools.extend(get_reid_tool_definitions())
    
    from .semantic import get_semantic_tool_definitions
    tools.extend(get_semantic_tool_definitions())
    
    from .agentic_interface import get_agentic_tool_definitions
    tools.extend(get_agentic_tool_definitions())
    
    return tools


def get_tool_count():
    """Get total tool count"""
    return len(get_all_tool_definitions())


__all__ = [
    # Version
    "__version__",
    
    # Modules
    "vlm",
    "tools",
    "memory",
    "detection",
    "segmentation",
    "agent",
    "accessibility",
    "privacy",
    "displays",
    
    # Tool access
    "VISION_TOOLS",
    "get_tool_definitions",
    "get_tool_names",
    "get_all_tool_definitions",
    "get_tool_count",
    "format_for_openai",
    "format_for_anthropic",
    
    # Core classes
    "VisionTools",
    "ToolExecutor",
    "VisionAssistant",
    "execute_tool",
    "create_vision_assistant",
    
    # Memory
    "ScreenStateRegistry",
    "SemanticMemory",
    "StateComparator",
    "ScreenState",
    "remember",
    "recall",
    "what_changed",
    
    # Detection
    "GroundingDINO",
    "GroundedBox",
    "detect",
    "ground",
    
    # Segmentation
    "SAM2",
    "SegmentMask",
    "segment_at",
    "segment_text",
    
    # Agent
    "AgentSupport",
    "Observation",
    "ActionResult",
    "observe",
    "verify",
    
    # Accessibility
    "AccessibilityBuilder",
    "AccessibilityTree",
    "UIElement",
    "ElementRole",
    "build_tree",
    
    # Privacy
    "PrivacyDetector",
    "SensitiveRegion",
    "SensitivityLevel",
    "detect_sensitive",
    "redact",
    
    # Displays
    "DisplayManager",
    "DisplayInfo",
    "list_displays",
    "capture_display",
]