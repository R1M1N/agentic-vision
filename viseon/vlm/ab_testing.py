"""
A/B Testing Framework

Provides experiment management for VLM models:
- Experiment definition and tracking
- Traffic splitting
- Metrics collection
- Statistical analysis
"""

import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENTS_DIR = Path.home() / ".cache" / "viseon" / "experiments"


class ExperimentStatus(Enum):
    """Status of an experiment"""
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass
class Variant:
    """A variant in an A/B test"""
    name: str
    model_name: str
    model_version: str = "latest"
    weight: float = 1.0  # Relative traffic weight
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    # Collected metrics
    sample_count: int = 0
    latencies: List[float] = field(default_factory=list)
    custom_metrics: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    
    def record_latency(self, latency: float):
        self.latencies.append(latency)
        self.sample_count += 1
    
    def record_metric(self, name: str, value: float):
        self.custom_metrics[name].append(value)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get variant statistics"""
        latency_stats = {}
        if self.latencies:
            latencies = np.array(self.latencies)
            latency_stats = {
                "mean": float(np.mean(latencies)),
                "std": float(np.std(latencies)),
                "p50": float(np.percentile(latencies, 50)),
                "p95": float(np.percentile(latencies, 95)),
                "p99": float(np.percentile(latencies, 99)),
            }
        
        custom_stats = {}
        for name, values in self.custom_metrics.items():
            if values:
                arr = np.array(values)
                custom_stats[name] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr)),
                    "count": len(values),
                }
        
        return {
            "name": self.name,
            "model": f"{self.model_name}:{self.model_version}",
            "sample_count": self.sample_count,
            "weight": self.weight,
            "latency": latency_stats,
            "metrics": custom_stats,
        }


@dataclass
class ExperimentConfig:
    """Configuration for an A/B experiment"""
    name: str
    description: str = ""
    variants: List[Variant] = field(default_factory=list)
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    target_samples: int = 1000
    min_samples_per_variant: int = 100
    
    def add_variant(
        self,
        name: str,
        model_name: str,
        model_version: str = "latest",
        weight: float = 1.0,
        **parameters,
    ) -> "ExperimentConfig":
        """Add a variant to the experiment"""
        self.variants.append(Variant(
            name=name,
            model_name=model_name,
            model_version=model_version,
            weight=weight,
            parameters=parameters,
        ))
        return self
    
    def get_total_samples(self) -> int:
        return sum(v.sample_count for v in self.variants)


class ABTest:
    """
    A/B Testing for VLM models.
    
    Features:
    - Define experiments with multiple variants
    - Traffic splitting based on weights
    - Automatic metric collection
    - Statistical analysis
    
    Example:
        # Create experiment
        experiment = ABTest.create("caption_model_test")
        experiment.add_variant("control", "moondream3", "1.0.0", weight=0.5)
        experiment.add_variant("treatment", "florence2", "1.0.0", weight=0.5)
        
        # Start experiment
        ab = ABTest(experiment)
        ab.start()
        
        # Run with automatic variant selection
        for image in images:
            result, variant = ab.run(image, prompt="Describe")
            print(f"Used variant: {variant.name}")
        
        # Get results
        print(ab.get_results())
    """
    
    def __init__(
        self,
        config: ExperimentConfig,
        experiments_dir: Optional[Path] = None,
        auto_save: bool = True,
    ):
        """
        Initialize A/B test.
        
        Args:
            config: Experiment configuration
            experiments_dir: Directory for experiment data
            auto_save: Auto-save after each sample
        """
        self.config = config
        self.experiments_dir = Path(experiments_dir) if experiments_dir else DEFAULT_EXPERIMENTS_DIR
        self.auto_save = auto_save
        
        self._models: Dict[str, Any] = {}
        self._weights: List[float] = []
        self._variants: List[Variant] = []
        
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def create(
        cls,
        name: str,
        description: str = "",
        target_samples: int = 1000,
    ) -> ExperimentConfig:
        """Create a new experiment configuration"""
        return ExperimentConfig(
            name=name,
            description=description,
            target_samples=target_samples,
        )
    
    def start(self):
        """Start the experiment"""
        if self.config.status == ExperimentStatus.RUNNING:
            logger.warning("Experiment already running")
            return
        
        if not self.config.variants:
            raise ValueError("No variants defined")
        
        # Normalize weights
        total_weight = sum(v.weight for v in self.config.variants)
        self._weights = [v.weight / total_weight for v in self.config.variants]
        self._variants = self.config.variants
        
        # Load models
        from .loader import VLMLoader
        loader = VLMLoader()
        
        for variant in self.config.variants:
            key = f"{variant.model_name}:{variant.model_version}"
            if key not in self._models:
                try:
                    model = loader.load(variant.model_name, **variant.parameters)
                    self._models[key] = model
                    logger.info(f"Loaded model for variant {variant.name}: {key}")
                except Exception as e:
                    logger.error(f"Failed to load model for variant {variant.name}: {e}")
                    raise
        
        self.config.status = ExperimentStatus.RUNNING
        self.config.started_at = time.time()
        
        if self.auto_save:
            self._save()
        
        logger.info(f"Started experiment: {self.config.name}")
    
    def stop(self):
        """Stop the experiment"""
        self.config.status = ExperimentStatus.COMPLETED
        self.config.ended_at = time.time()
        
        # Unload models
        for key, model in self._models.items():
            if hasattr(model, 'unload'):
                model.unload()
        self._models.clear()
        
        if self.auto_save:
            self._save()
        
        logger.info(f"Stopped experiment: {self.config.name}")
    
    def pause(self):
        """Pause the experiment"""
        self.config.status = ExperimentStatus.PAUSED
        if self.auto_save:
            self._save()
    
    def resume(self):
        """Resume a paused experiment"""
        if self.config.status != ExperimentStatus.PAUSED:
            raise ValueError("Experiment not paused")
        self.config.status = ExperimentStatus.RUNNING
        if self.auto_save:
            self._save()
    
    def select_variant(self) -> Variant:
        """Select a variant based on weights"""
        return random.choices(self._variants, weights=self._weights, k=1)[0]
    
    def run(
        self,
        image: Union[Image.Image, str, np.ndarray],
        prompt: str = "",
        task: str = "query",
        variant: Optional[Variant] = None,
        **kwargs,
    ) -> Tuple[Any, Variant]:
        """
        Run inference with automatic variant selection.
        
        Args:
            image: Input image
            prompt: Query/prompt
            task: Task type
            variant: Optional forced variant
            
        Returns:
            Tuple of (result, variant used)
        """
        if self.config.status != ExperimentStatus.RUNNING:
            raise ValueError("Experiment not running")
        
        # Select variant
        if variant is None:
            variant = self.select_variant()
        
        # Get model
        key = f"{variant.model_name}:{variant.model_version}"
        model = self._models.get(key)
        if not model:
            raise ValueError(f"Model not loaded: {key}")
        
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Run inference
        start_time = time.time()
        
        if task == "query" and hasattr(model, 'query'):
            result = model.query(image, prompt, **kwargs)
            output = result.answer or result.text
        elif task == "caption" and hasattr(model, 'caption'):
            result = model.caption(image, **kwargs)
            output = result.caption or result.text
        elif task == "detect" and hasattr(model, 'detect'):
            result = model.detect(image, prompt, **kwargs)
            output = result.boxes
        else:
            result = model(image, prompt, task=task, **kwargs)
            output = result
        
        latency = time.time() - start_time
        
        # Record metrics
        variant.record_latency(latency)
        
        if self.auto_save and variant.sample_count % 10 == 0:
            self._save()
        
        return output, variant
    
    def record_metric(
        self,
        variant_name: str,
        metric_name: str,
        value: float,
    ):
        """Record a custom metric for a variant"""
        for v in self.config.variants:
            if v.name == variant_name:
                v.record_metric(metric_name, value)
                break
    
    def get_results(self) -> Dict[str, Any]:
        """Get experiment results and statistics"""
        results = {
            "experiment": self.config.name,
            "description": self.config.description,
            "status": self.config.status.value,
            "total_samples": self.config.get_total_samples(),
            "target_samples": self.config.target_samples,
            "duration_seconds": None,
            "variants": [],
        }
        
        if self.config.started_at:
            end = self.config.ended_at or time.time()
            results["duration_seconds"] = end - self.config.started_at
        
        # Variant stats
        for variant in self.config.variants:
            results["variants"].append(variant.get_stats())
        
        # Winner determination (based on latency for now)
        if len(self.config.variants) >= 2:
            variants_with_latency = [
                (v, v.get_stats()["latency"].get("mean", float('inf')))
                for v in self.config.variants
                if v.latencies
            ]
            if variants_with_latency:
                winner = min(variants_with_latency, key=lambda x: x[1])
                results["winner"] = {
                    "name": winner[0].name,
                    "metric": "latency_mean",
                    "value": winner[1],
                }
        
        return results
    
    def compare_variants(
        self,
        metric: str = "latency",
    ) -> Dict[str, Any]:
        """Statistical comparison of variants"""
        if len(self.config.variants) < 2:
            return {"error": "Need at least 2 variants"}
        
        v1 = self.config.variants[0]
        v2 = self.config.variants[1]
        
        if metric == "latency":
            data1 = np.array(v1.latencies) if v1.latencies else np.array([])
            data2 = np.array(v2.latencies) if v2.latencies else np.array([])
        else:
            data1 = np.array(v1.custom_metrics.get(metric, []))
            data2 = np.array(v2.custom_metrics.get(metric, []))
        
        if len(data1) < 2 or len(data2) < 2:
            return {"error": "Not enough samples"}
        
        # Simple comparison
        mean1, mean2 = np.mean(data1), np.mean(data2)
        std1, std2 = np.std(data1), np.std(data2)
        
        diff = mean2 - mean1
        pct_diff = (diff / mean1 * 100) if mean1 != 0 else 0
        
        return {
            "metric": metric,
            "variants": [v1.name, v2.name],
            "means": [float(mean1), float(mean2)],
            "stds": [float(std1), float(std2)],
            "sample_sizes": [len(data1), len(data2)],
            "difference": float(diff),
            "pct_difference": float(pct_diff),
            "better_variant": v1.name if mean1 < mean2 else v2.name,
        }
    
    def _save(self):
        """Save experiment to disk"""
        exp_file = self.experiments_dir / f"{self.config.name}.json"
        
        data = {
            "name": self.config.name,
            "description": self.config.description,
            "status": self.config.status.value,
            "created_at": self.config.created_at,
            "started_at": self.config.started_at,
            "ended_at": self.config.ended_at,
            "target_samples": self.config.target_samples,
            "variants": [
                {
                    "name": v.name,
                    "model_name": v.model_name,
                    "model_version": v.model_version,
                    "weight": v.weight,
                    "parameters": v.parameters,
                    "sample_count": v.sample_count,
                    "latencies": v.latencies[-100:],  # Keep last 100
                    "custom_metrics": {k: list(vals[-100:]) for k, vals in v.custom_metrics.items()},
                }
                for v in self.config.variants
            ],
        }
        
        with open(exp_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, name: str, experiments_dir: Optional[Path] = None) -> "ABTest":
        """Load an experiment from disk"""
        exp_dir = Path(experiments_dir) if experiments_dir else DEFAULT_EXPERIMENTS_DIR
        exp_file = exp_dir / f"{name}.json"
        
        if not exp_file.exists():
            raise ValueError(f"Experiment {name} not found")
        
        with open(exp_file, 'r') as f:
            data = json.load(f)
        
        config = ExperimentConfig(
            name=data["name"],
            description=data.get("description", ""),
            status=ExperimentStatus(data.get("status", "draft")),
            created_at=data.get("created_at", time.time()),
            started_at=data.get("started_at"),
            ended_at=data.get("ended_at"),
            target_samples=data.get("target_samples", 1000),
        )
        
        for v_data in data.get("variants", []):
            variant = Variant(
                name=v_data["name"],
                model_name=v_data["model_name"],
                model_version=v_data.get("model_version", "latest"),
                weight=v_data.get("weight", 1.0),
                parameters=v_data.get("parameters", {}),
            )
            variant.sample_count = v_data.get("sample_count", 0)
            variant.latencies = v_data.get("latencies", [])
            for k, vals in v_data.get("custom_metrics", {}).items():
                variant.custom_metrics[k] = vals
            config.variants.append(variant)
        
        return cls(config, experiments_dir=exp_dir)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_experiment(
    name: str,
    control_model: str,
    treatment_model: str,
    control_version: str = "latest",
    treatment_version: str = "latest",
    target_samples: int = 1000,
) -> ABTest:
    """
    Create a simple A/B test between two models.
    
    Example:
        ab = create_experiment(
            "caption_test",
            control_model="moondream3",
            treatment_model="florence2",
        )
        ab.start()
    """
    config = ABTest.create(name, target_samples=target_samples)
    config.add_variant("control", control_model, control_version, weight=0.5)
    config.add_variant("treatment", treatment_model, treatment_version, weight=0.5)
    
    return ABTest(config)
