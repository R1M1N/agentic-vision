"""
Pre-built Pipelines

Ready-to-use workflow pipelines for common tasks:
- detect_and_ocr: Detection → OCR on regions
- detect_and_caption: Detection → Caption each region  
- document_analysis: Full document parsing
- gui_automation: Screen analysis → Action prediction
"""

from typing import List, Optional, Tuple

from PIL import Image

from . import Detection, Workflow, WorkflowResult, ExecutionGraph
from .detection import YOLODetectionAgent, Florence2DetectionAgent, BoundingBoxSelectAgent
from .ocr import OCRAgent, DocumentOCRAgent, TableOCRAgent
from .vqa import VQAAgent, CaptionAgent, ReasoningAgent
from .utils import FilterAgent, NMSAgent, CropAgent, ClassifyAgent
from .gui import GUIAgent, ScreenUnderstandAgent, ElementLocatorAgent


def detect_and_ocr(
    image: Image.Image,
    classes: List[str] = ["text", "document", "sign"],
    model: str = "florence2",
    ocr_model: str = "hunyuan_ocr",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Detect text regions and OCR each one.
    
    Pipeline: Detect → Filter → OCR
    
    Example:
        result, graph = detect_and_ocr(image, classes=["receipt", "document"])
        for text in result.detections.data["text"]:
            print(text)
    """
    workflow = Workflow([
        BoundingBoxSelectAgent(classes=classes, model=model),
        FilterAgent(min_confidence=0.3),
        OCRAgent(model=ocr_model),
    ])
    
    return workflow.execute(image)


def detect_and_caption(
    image: Image.Image,
    classes: List[str],
    model: str = "florence2",
    caption_length: str = "normal",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Detect objects and caption each region.
    
    Pipeline: Detect → NMS → Caption
    
    Example:
        result, graph = detect_and_caption(image, classes=["person", "animal"])
        for i, caption in enumerate(result.detections.data["captions"]):
            print(f"{result.detections.labels[i]}: {caption}")
    """
    workflow = Workflow([
        BoundingBoxSelectAgent(classes=classes, model=model),
        NMSAgent(iou_threshold=0.5),
        CaptionAgent(length=caption_length),
    ])
    
    return workflow.execute(image)


def detect_and_classify(
    image: Image.Image,
    detection_classes: List[str],
    classification_categories: List[str],
    model: str = "florence2",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Detect objects and classify each into finer categories.
    
    Pipeline: Detect → Classify
    
    Example:
        result, graph = detect_and_classify(
            image,
            detection_classes=["animal"],
            classification_categories=["cat", "dog", "bird"],
        )
    """
    workflow = Workflow([
        BoundingBoxSelectAgent(classes=detection_classes, model=model),
        ClassifyAgent(categories=classification_categories),
    ])
    
    return workflow.execute(image)


def detect_vqa(
    image: Image.Image,
    classes: List[str],
    question: str,
    model: str = "florence2",
    vqa_model: str = "moondream3",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Detect objects and answer question about each.
    
    Pipeline: Detect → VQA
    
    Example:
        result, graph = detect_vqa(
            image,
            classes=["person"],
            question="What is this person wearing?",
        )
        for answer in result.detections.data["answers"]:
            print(answer)
    """
    workflow = Workflow([
        BoundingBoxSelectAgent(classes=classes, model=model),
        VQAAgent(question=question, model=vqa_model),
    ])
    
    return workflow.execute(image)


def document_analysis(
    image: Image.Image,
    model: str = "dolphin_v2",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Full document parsing with text, tables, and formulas.
    
    Pipeline: DocumentOCR
    
    Example:
        result, graph = document_analysis(pdf_page)
        print(result.detections.data["text"])
        print(result.detections.data["tables"])
    """
    workflow = Workflow([
        DocumentOCRAgent(model=model),
    ])
    
    return workflow.execute(image)


def table_extraction(
    image: Image.Image,
    model: str = "hunyuan_ocr",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Extract tables from document.
    
    Pipeline: TableOCR
    
    Example:
        result, graph = table_extraction(spreadsheet_image)
        for table_html in result.detections.data["tables"]:
            print(table_html)
    """
    workflow = Workflow([
        TableOCRAgent(model=model),
    ])
    
    return workflow.execute(image)


def gui_automation(
    screenshot: Image.Image,
    instruction: str,
    model: str = "fara",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Predict action from screenshot.
    
    Pipeline: ScreenUnderstand → GUIAgent
    
    Example:
        result, graph = gui_automation(screen, "Click the login button")
        action = result.detections.data["action"]
        print(f"Action: {action['action']} at ({action['x']}, {action['y']})")
    """
    workflow = Workflow([
        ScreenUnderstandAgent(model=model),
        GUIAgent(instruction=instruction, model=model),
    ])
    
    return workflow.execute(screenshot)


def find_and_click(
    screenshot: Image.Image,
    element: str,
    model: str = "fara",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Find UI element and return click location.
    
    Pipeline: ElementLocator
    
    Example:
        result, graph = find_and_click(screen, "submit button")
        if len(result.detections) > 0:
            box = result.detections.xyxy[0]
            click_x = (box[0] + box[2]) / 2
            click_y = (box[1] + box[3]) / 2
    """
    workflow = Workflow([
        ElementLocatorAgent(element=element, model=model),
    ])
    
    return workflow.execute(screenshot)


def full_scene_analysis(
    image: Image.Image,
    model: str = "florence2",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Complete scene analysis: detect, caption, OCR.
    
    Pipeline: Detect all → Caption → OCR text regions
    
    Returns comprehensive scene understanding.
    """
    workflow = Workflow([
        Florence2DetectionAgent(classes=["*"]),  # Detect everything
        CaptionAgent(length="detailed"),
        OCRAgent(),
    ])
    
    return workflow.execute(image)


def safety_inspection(
    image: Image.Image,
    question: str = "Is this person wearing proper safety equipment?",
) -> Tuple[WorkflowResult, ExecutionGraph]:
    """
    Safety inspection workflow.
    
    Pipeline: Detect person → Reason about safety
    """
    workflow = Workflow([
        BoundingBoxSelectAgent(classes=["person", "worker"]),
        ReasoningAgent(question=question),
    ])
    
    return workflow.execute(image)


# =============================================================================
# WORKFLOW BUILDER
# =============================================================================

class WorkflowBuilder:
    """
    Fluent API for building workflows.
    
    Example:
        result, graph = (
            WorkflowBuilder()
            .detect(["person", "car"])
            .filter(min_confidence=0.5)
            .caption()
            .run(image)
        )
    """
    
    def __init__(self):
        self._agents = []
    
    def detect(
        self,
        classes: List[str],
        model: str = "florence2",
    ) -> "WorkflowBuilder":
        """Add detection step"""
        self._agents.append(BoundingBoxSelectAgent(classes=classes, model=model))
        return self
    
    def yolo(self, model_path: str = "yolov8n.pt") -> "WorkflowBuilder":
        """Add YOLO detection"""
        self._agents.append(YOLODetectionAgent(model_path=model_path))
        return self
    
    def filter(
        self,
        min_confidence: Optional[float] = None,
        classes: Optional[List[str]] = None,
    ) -> "WorkflowBuilder":
        """Add filter step"""
        self._agents.append(FilterAgent(
            min_confidence=min_confidence,
            classes=classes,
        ))
        return self
    
    def nms(self, iou_threshold: float = 0.5) -> "WorkflowBuilder":
        """Add NMS step"""
        self._agents.append(NMSAgent(iou_threshold=iou_threshold))
        return self
    
    def ocr(self, model: str = "hunyuan_ocr") -> "WorkflowBuilder":
        """Add OCR step"""
        self._agents.append(OCRAgent(model=model))
        return self
    
    def caption(self, length: str = "normal") -> "WorkflowBuilder":
        """Add caption step"""
        self._agents.append(CaptionAgent(length=length))
        return self
    
    def vqa(self, question: str) -> "WorkflowBuilder":
        """Add VQA step"""
        self._agents.append(VQAAgent(question=question))
        return self
    
    def classify(self, categories: List[str]) -> "WorkflowBuilder":
        """Add classification step"""
        self._agents.append(ClassifyAgent(categories=categories))
        return self
    
    def crop(self) -> "WorkflowBuilder":
        """Add crop step"""
        self._agents.append(CropAgent())
        return self
    
    def reason(self, question: str) -> "WorkflowBuilder":
        """Add reasoning step"""
        self._agents.append(ReasoningAgent(question=question))
        return self
    
    def build(self) -> Workflow:
        """Build the workflow"""
        return Workflow(self._agents)
    
    def run(self, image: Image.Image) -> Tuple[WorkflowResult, ExecutionGraph]:
        """Build and run workflow"""
        return self.build().execute(image)
