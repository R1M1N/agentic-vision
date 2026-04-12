"""
VQA and Caption Agents

Agents for visual question answering and captioning:
- VQAAgent: Answer questions about images
- CaptionAgent: Generate image descriptions
- ReasoningAgent: Chain-of-thought reasoning
"""

import gc
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from . import Agent, AgentType, Detection

logger = logging.getLogger(__name__)


class VQAAgent(Agent):
    """
    Visual Question Answering agent.
    
    Answers questions about the image or detected regions.
    
    Example:
        agent = VQAAgent(question="What color is this?")
        result = agent(image, detections)
        for answer in result.data["answers"]:
            print(answer)
    """
    
    agent_type = AgentType.VQA
    
    def __init__(
        self,
        question: str,
        model: str = "moondream3",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or f"VQA({question[:20]}...)", auto_unload=auto_unload)
        self.question = question
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "moondream3":
            from ..vlm.models.moondream3 import Moondream3
            self._model = Moondream3()
        elif self.model_name == "qwen_vl":
            from ..vlm.models.qwen_vl import QwenVL
            self._model = QwenVL()
        elif self.model_name == "minicpm_v":
            from ..vlm.models.minicpm_v import MiniCPMV
            self._model = MiniCPMV()
        else:
            from ..vlm.models.moondream3 import Moondream3
            self._model = Moondream3()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if len(detections) == 0:
            # VQA on full image
            result = self._model.query(image, self.question)
            
            return Detection(
                xyxy=np.array([[0, 0, image.width, image.height]]),
                confidence=np.array([1.0]),
                class_id=np.array([0]),
                labels=["answer"],
                data={"answers": [result.answer], "question": self.question},
            )
        
        # VQA on each detection region
        answers = []
        for i in range(len(detections)):
            box = detections.xyxy[i]
            x1, y1, x2, y2 = map(int, box)
            crop = image.crop((x1, y1, x2, y2))
            
            result = self._model.query(crop, self.question)
            answers.append(result.answer)
        
        new_data = dict(detections.data)
        new_data["answers"] = answers
        new_data["question"] = self.question
        
        return Detection(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            labels=detections.labels,
            data=new_data,
        )


class CaptionAgent(Agent):
    """
    Generate captions for images or regions.
    
    Example:
        agent = CaptionAgent(length="detailed")
        result = agent(image, detections)
        for caption in result.data["captions"]:
            print(caption)
    """
    
    agent_type = AgentType.CAPTION
    
    def __init__(
        self,
        length: str = "normal",
        model: str = "moondream3",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "Caption", auto_unload=auto_unload)
        self.length = length
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "moondream3":
            from ..vlm.models.moondream3 import Moondream3
            self._model = Moondream3()
        elif self.model_name == "florence2":
            from ..vlm.models.florence2 import Florence2
            self._model = Florence2()
        else:
            from ..vlm.models.qwen_vl import QwenVL
            self._model = QwenVL()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if len(detections) == 0:
            # Caption full image
            result = self._model.caption(image, length=self.length)
            
            return Detection(
                xyxy=np.array([[0, 0, image.width, image.height]]),
                confidence=np.array([1.0]),
                class_id=np.array([0]),
                labels=["caption"],
                data={"captions": [result.caption]},
            )
        
        # Caption each detection region
        captions = []
        for i in range(len(detections)):
            box = detections.xyxy[i]
            x1, y1, x2, y2 = map(int, box)
            crop = image.crop((x1, y1, x2, y2))
            
            result = self._model.caption(crop, length=self.length)
            captions.append(result.caption)
        
        new_data = dict(detections.data)
        new_data["captions"] = captions
        
        return Detection(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            labels=detections.labels,
            data=new_data,
        )


class ReasoningAgent(Agent):
    """
    Chain-of-thought reasoning about images.
    
    Uses Qwen3-VL-Thinking for step-by-step analysis.
    
    Example:
        agent = ReasoningAgent(question="Is this person wearing safety gear?")
        result = agent(image, detections)
        print(result.data["reasoning"])
        print(result.data["answer"])
    """
    
    agent_type = AgentType.VQA
    
    def __init__(
        self,
        question: str,
        model: str = "qwen3_vl_thinking",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "Reasoning", auto_unload=auto_unload)
        self.question = question
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        from ..vlm.models.qwen_vl import QwenVL
        self._model = QwenVL(model_variant="thinking")
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if len(detections) == 0:
            result = self._model.query(image, self.question, reasoning=True)
            
            return Detection(
                xyxy=np.array([[0, 0, image.width, image.height]]),
                confidence=np.array([1.0]),
                class_id=np.array([0]),
                labels=["reasoning"],
                data={
                    "reasoning": result.reasoning,
                    "answer": result.answer,
                    "question": self.question,
                },
            )
        
        # Reasoning on each detection
        reasonings = []
        answers = []
        for i in range(len(detections)):
            box = detections.xyxy[i]
            x1, y1, x2, y2 = map(int, box)
            crop = image.crop((x1, y1, x2, y2))
            
            result = self._model.query(crop, self.question, reasoning=True)
            reasonings.append(result.reasoning)
            answers.append(result.answer)
        
        new_data = dict(detections.data)
        new_data["reasonings"] = reasonings
        new_data["answers"] = answers
        new_data["question"] = self.question
        
        return Detection(
            xyxy=detections.xyxy,
            confidence=detections.confidence,
            class_id=detections.class_id,
            labels=detections.labels,
            data=new_data,
        )
