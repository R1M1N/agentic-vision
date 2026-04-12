"""
GUI and Agent-based Agents

Agents for screen automation and agentic tasks:
- GUIAgent: Predict actions from screenshots
- ScreenUnderstandAgent: Understand screen content
- ElementLocatorAgent: Find UI elements
"""

import gc
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from . import Agent, AgentType, Detection

logger = logging.getLogger(__name__)


class GUIAgent(Agent):
    """
    GUI automation agent - predicts actions from screenshots.
    
    Example:
        agent = GUIAgent()
        result = agent(screenshot, Detection.empty())
        action = result.data["action"]  # {'type': 'click', 'x': 0.5, 'y': 0.3}
    """
    
    agent_type = AgentType.CUSTOM
    
    def __init__(
        self,
        instruction: str,
        model: str = "fara",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "GUIAgent", auto_unload=auto_unload)
        self.instruction = instruction
        self.model_name = model
        self.history: List[Dict] = []
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "fara":
            from ..vlm.models.fara import Fara
            self._model = Fara()
        elif self.model_name == "ui_tars":
            from ..vlm.models.ui_tars import UITARS
            self._model = UITARS()
        else:
            from ..vlm.models.fara import Fara
            self._model = Fara()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        result = self._model.act(image, self.instruction, history=self.history)
        action = result.action or {"action": "none"}
        
        # Store in history
        self.history.append({
            "instruction": self.instruction,
            "action": action,
        })
        
        # Convert action to detection format
        if "x" in action and "y" in action:
            x, y = action["x"], action["y"]
            # Normalize if absolute
            if x > 1:
                x /= image.width
            if y > 1:
                y /= image.height
            
            # Create point-based detection
            xyxy = np.array([[
                x * image.width - 5,
                y * image.height - 5,
                x * image.width + 5,
                y * image.height + 5,
            ]])
        else:
            xyxy = np.array([[0, 0, image.width, image.height]])
        
        return Detection(
            xyxy=xyxy,
            confidence=np.array([1.0]),
            class_id=np.array([0]),
            labels=[action.get("action", "none")],
            data={"action": action, "instruction": self.instruction},
        )


class ScreenUnderstandAgent(Agent):
    """
    Describe and understand screen content.
    
    Example:
        agent = ScreenUnderstandAgent()
        result = agent(screenshot, Detection.empty())
        print(result.data["description"])
    """
    
    agent_type = AgentType.CAPTION
    
    def __init__(
        self,
        model: str = "fara",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or "ScreenUnderstand", auto_unload=auto_unload)
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "fara":
            from ..vlm.models.fara import Fara
            self._model = Fara()
        elif self.model_name == "ui_tars":
            from ..vlm.models.ui_tars import UITARS
            self._model = UITARS()
        else:
            from ..vlm.models.moondream3 import Moondream3
            self._model = Moondream3()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if hasattr(self._model, 'understand'):
            result = self._model.understand(image)
            description = result.text
        else:
            result = self._model.caption(image, length="long")
            description = result.caption or result.text
        
        return Detection(
            xyxy=np.array([[0, 0, image.width, image.height]]),
            confidence=np.array([1.0]),
            class_id=np.array([0]),
            labels=["screen"],
            data={"description": description},
        )


class ElementLocatorAgent(Agent):
    """
    Find specific UI elements in screenshots.
    
    Example:
        agent = ElementLocatorAgent(element="login button")
        result = agent(screenshot, Detection.empty())
        for box in result.xyxy:
            print(f"Found at: {box}")
    """
    
    agent_type = AgentType.DETECTION
    
    def __init__(
        self,
        element: str,
        model: str = "fara",
        auto_unload: bool = True,
        name: Optional[str] = None,
    ):
        super().__init__(name=name or f"LocateElement({element})", auto_unload=auto_unload)
        self.element = element
        self.model_name = model
    
    def load_model(self):
        if self._loaded:
            return
        
        if self.model_name == "fara":
            from ..vlm.models.fara import Fara
            self._model = Fara()
        elif self.model_name == "ui_tars":
            from ..vlm.models.ui_tars import UITARS
            self._model = UITARS()
        else:
            from ..vlm.models.florence2 import Florence2
            self._model = Florence2()
        
        self._model.load()
        self._loaded = True
    
    def process(self, image: Image.Image, detections: Detection) -> Detection:
        self.load_model()
        
        if hasattr(self._model, 'ground'):
            result = self._model.ground(image, self.element)
        else:
            result = self._model.detect(image, self.element)
        
        if len(result.boxes) == 0:
            return Detection.empty()
        
        w, h = image.size
        xyxy = np.array([
            [b.x_min * w, b.y_min * h, b.x_max * w, b.y_max * h]
            for b in result.boxes
        ])
        conf = np.array([b.confidence for b in result.boxes])
        
        return Detection(
            xyxy=xyxy,
            confidence=conf,
            class_id=np.zeros(len(xyxy), dtype=int),
            labels=[self.element] * len(xyxy),
        )
