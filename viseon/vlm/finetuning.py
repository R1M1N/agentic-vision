"""
Custom Fine-tuning Pipeline

Provides fine-tuning capabilities for VLM models:
- LoRA/QLoRA fine-tuning
- Dataset preparation
- Training management
- Evaluation metrics
"""

import gc
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path.home() / ".cache" / "viseon" / "finetuned"


class DatasetType(Enum):
    """Types of training datasets"""
    VQA = "vqa"  # Visual Q&A
    CAPTION = "caption"  # Image captioning
    DETECTION = "detection"  # Object detection
    INSTRUCTION = "instruction"  # Instruction following
    CONVERSATION = "conversation"  # Multi-turn conversation


@dataclass
class TrainingExample:
    """A single training example"""
    image_path: str
    prompt: str
    response: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "image": self.image_path,
            "prompt": self.prompt,
            "response": self.response,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "TrainingExample":
        return cls(
            image_path=data["image"],
            prompt=data["prompt"],
            response=data["response"],
            metadata=data.get("metadata", {}),
        )


@dataclass
class TrainingConfig:
    """Configuration for fine-tuning"""
    # Model
    base_model: str = "moondream3"
    model_id: Optional[str] = None
    
    # LoRA
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    
    # Quantization
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    
    # Training
    num_epochs: int = 3
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.3
    
    # Data
    max_length: int = 2048
    
    # Output
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    save_steps: int = 100
    logging_steps: int = 10
    
    def to_dict(self) -> Dict:
        return {
            "base_model": self.base_model,
            "model_id": self.model_id,
            "use_lora": self.use_lora,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": self.target_modules,
            "use_4bit": self.use_4bit,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "output_dir": self.output_dir,
        }


@dataclass
class TrainingMetrics:
    """Metrics from training"""
    epoch: int
    step: int
    loss: float
    learning_rate: float
    grad_norm: Optional[float] = None
    eval_loss: Optional[float] = None
    
    def to_dict(self) -> Dict:
        return {
            "epoch": self.epoch,
            "step": self.step,
            "loss": self.loss,
            "learning_rate": self.learning_rate,
            "grad_norm": self.grad_norm,
            "eval_loss": self.eval_loss,
        }


class VLMDataset:
    """
    Dataset for VLM fine-tuning.
    
    Example:
        dataset = VLMDataset()
        dataset.add_example("img.jpg", "What is this?", "A cat")
        dataset.save("my_dataset.json")
        
        # Or load from folder
        dataset = VLMDataset.from_folder("images/", prompt="Describe")
    """
    
    def __init__(self, examples: Optional[List[TrainingExample]] = None):
        self.examples = examples or []
    
    def add_example(
        self,
        image_path: str,
        prompt: str,
        response: str,
        **metadata,
    ):
        """Add a training example"""
        self.examples.append(TrainingExample(
            image_path=image_path,
            prompt=prompt,
            response=response,
            metadata=metadata,
        ))
    
    def add_vqa(self, image: str, question: str, answer: str):
        """Add VQA example"""
        self.add_example(image, question, answer, type="vqa")
    
    def add_caption(self, image: str, caption: str):
        """Add captioning example"""
        self.add_example(image, "Describe this image.", caption, type="caption")
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __iter__(self):
        return iter(self.examples)
    
    def __getitem__(self, idx) -> TrainingExample:
        return self.examples[idx]
    
    def save(self, path: str):
        """Save dataset to JSON"""
        data = [e.to_dict() for e in self.examples]
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "VLMDataset":
        """Load dataset from JSON"""
        with open(path, 'r') as f:
            data = json.load(f)
        examples = [TrainingExample.from_dict(d) for d in data]
        return cls(examples)
    
    @classmethod
    def from_folder(
        cls,
        folder: str,
        prompt: str = "Describe this image in detail.",
        caption_file: Optional[str] = None,
        extensions: List[str] = [".jpg", ".jpeg", ".png"],
    ) -> "VLMDataset":
        """
        Create dataset from image folder.
        
        If caption_file provided, reads captions from it.
        Otherwise, uses placeholder (for auto-captioning later).
        """
        folder = Path(folder)
        dataset = cls()
        
        # Load captions if provided
        captions = {}
        if caption_file and Path(caption_file).exists():
            with open(caption_file, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t', 1)
                    if len(parts) == 2:
                        captions[parts[0]] = parts[1]
        
        # Find images
        for ext in extensions:
            for img_path in folder.glob(f"*{ext}"):
                name = img_path.name
                caption = captions.get(name, "[PLACEHOLDER]")
                dataset.add_caption(str(img_path), caption)
        
        return dataset
    
    def split(self, ratio: float = 0.9) -> Tuple["VLMDataset", "VLMDataset"]:
        """Split into train/val sets"""
        import random
        examples = list(self.examples)
        random.shuffle(examples)
        split_idx = int(len(examples) * ratio)
        return VLMDataset(examples[:split_idx]), VLMDataset(examples[split_idx:])
    
    def auto_caption(self, model: Any, replace_placeholder: bool = True):
        """Auto-generate captions using a VLM model"""
        from PIL import Image
        
        for example in self.examples:
            if replace_placeholder and example.response != "[PLACEHOLDER]":
                continue
            
            try:
                img = Image.open(example.image_path).convert("RGB")
                if hasattr(model, 'caption'):
                    result = model.caption(img)
                    example.response = result.caption or result.text
                elif hasattr(model, 'query'):
                    result = model.query(img, example.prompt)
                    example.response = result.answer or result.text
            except Exception as e:
                logger.warning(f"Failed to caption {example.image_path}: {e}")


class VLMTrainer:
    """
    Fine-tuning trainer for VLM models.
    
    Uses LoRA/QLoRA for efficient training.
    
    Example:
        trainer = VLMTrainer(config)
        trainer.prepare_model()
        trainer.train(dataset)
        trainer.save("my_finetuned_model")
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.peft_model = None
        self._metrics: List[TrainingMetrics] = []
    
    def prepare_model(self):
        """Load and prepare model for training"""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        except ImportError:
            raise ImportError(
                "Fine-tuning requires: pip install peft transformers bitsandbytes"
            )
        
        # Get model ID
        from .loader import MODEL_REGISTRY
        model_info = MODEL_REGISTRY.get(self.config.base_model, {})
        model_id = self.config.model_id or model_info.get("model_id")
        
        if not model_id:
            raise ValueError(f"Unknown model: {self.config.base_model}")
        
        # Quantization config
        bnb_config = None
        if self.config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, self.config.bnb_4bit_compute_dtype),
                bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=True,
            )
        
        # Load model
        logger.info(f"Loading model: {model_id}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # Load tokenizer/processor
        self.tokenizer = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        
        # Prepare for training
        if self.config.use_4bit:
            self.model = prepare_model_for_kbit_training(self.model)
        
        # Apply LoRA
        if self.config.use_lora:
            lora_config = LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self.config.target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.peft_model = get_peft_model(self.model, lora_config)
            logger.info(f"Applied LoRA with r={self.config.lora_r}")
            self.peft_model.print_trainable_parameters()
        
        return self
    
    def train(
        self,
        train_dataset: VLMDataset,
        eval_dataset: Optional[VLMDataset] = None,
        callbacks: Optional[List[Callable]] = None,
    ):
        """
        Train the model.
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Optional evaluation dataset
            callbacks: Optional training callbacks
        """
        try:
            from transformers import TrainingArguments, Trainer
            from trl import SFTTrainer
        except ImportError:
            raise ImportError("Training requires: pip install trl")
        
        if self.peft_model is None:
            self.prepare_model()
        
        # Create output directory
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            max_grad_norm=self.config.max_grad_norm,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            save_total_limit=3,
            fp16=True,
            remove_unused_columns=False,
            report_to="none",
        )
        
        # Format dataset
        def format_example(example: TrainingExample) -> str:
            return f"<image>\nUser: {example.prompt}\nAssistant: {example.response}"
        
        train_texts = [format_example(e) for e in train_dataset]
        
        # Create trainer
        trainer = SFTTrainer(
            model=self.peft_model or self.model,
            args=training_args,
            train_dataset=train_texts,
            tokenizer=self.tokenizer,
            max_seq_length=self.config.max_length,
        )
        
        # Train
        logger.info("Starting training...")
        trainer.train()
        
        # Save config
        config_path = output_dir / "training_config.json"
        with open(config_path, 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2)
        
        logger.info(f"Training complete. Model saved to {output_dir}")
        return trainer
    
    def save(self, path: Optional[str] = None):
        """Save fine-tuned model"""
        save_path = Path(path or self.config.output_dir) / "final"
        save_path.mkdir(parents=True, exist_ok=True)
        
        if self.peft_model:
            self.peft_model.save_pretrained(save_path)
        else:
            self.model.save_pretrained(save_path)
        
        if self.tokenizer:
            self.tokenizer.save_pretrained(save_path)
        
        logger.info(f"Model saved to {save_path}")
    
    def merge_and_save(self, path: str):
        """Merge LoRA weights and save full model"""
        if not self.peft_model:
            raise ValueError("No LoRA model to merge")
        
        merged = self.peft_model.merge_and_unload()
        merged.save_pretrained(path)
        
        if self.tokenizer:
            self.tokenizer.save_pretrained(path)
        
        logger.info(f"Merged model saved to {path}")


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_trainer(
    base_model: str = "moondream3",
    output_dir: Optional[str] = None,
    **config_kwargs,
) -> VLMTrainer:
    """Create a trainer with default config"""
    config = TrainingConfig(
        base_model=base_model,
        output_dir=output_dir or str(DEFAULT_OUTPUT_DIR / base_model),
        **config_kwargs,
    )
    return VLMTrainer(config)


def quick_finetune(
    model: str,
    dataset_path: str,
    output_dir: Optional[str] = None,
    num_epochs: int = 3,
) -> str:
    """
    Quick fine-tuning helper.
    
    Example:
        model_path = quick_finetune(
            model="moondream3",
            dataset_path="my_data.json",
            num_epochs=2,
        )
    """
    dataset = VLMDataset.load(dataset_path)
    trainer = create_trainer(model, output_dir, num_epochs=num_epochs)
    trainer.train(dataset)
    trainer.save()
    return str(Path(trainer.config.output_dir) / "final")
