"""
Model Versioning System

Provides version control and management for VLM models:
- Model registry with versioning
- Alias management (latest, stable, etc.)
- Rollback capabilities
- Model comparison
"""

import hashlib
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# Default registry directory
DEFAULT_REGISTRY_DIR = Path.home() / ".cache" / "viseon" / "registry"


class ModelStage(Enum):
    """Model lifecycle stages"""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelVersion:
    """A specific model version"""
    name: str
    version: str
    model_id: str  # HuggingFace model ID or path
    stage: ModelStage = ModelStage.DEVELOPMENT
    created_at: float = field(default_factory=time.time)
    description: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    checksum: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "version": self.version,
            "model_id": self.model_id,
            "stage": self.stage.value,
            "created_at": self.created_at,
            "description": self.description,
            "metrics": self.metrics,
            "tags": self.tags,
            "parameters": self.parameters,
            "checksum": self.checksum,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "ModelVersion":
        data = dict(data)
        data["stage"] = ModelStage(data.get("stage", "development"))
        return cls(**data)


@dataclass
class ModelFamily:
    """A family of model versions"""
    name: str
    versions: Dict[str, ModelVersion] = field(default_factory=dict)
    aliases: Dict[str, str] = field(default_factory=dict)  # alias -> version
    default_version: Optional[str] = None
    
    def get_version(self, version: str) -> Optional[ModelVersion]:
        """Get a specific version or alias"""
        # Check if it's an alias
        if version in self.aliases:
            version = self.aliases[version]
        return self.versions.get(version)
    
    def get_latest(self) -> Optional[ModelVersion]:
        """Get the latest version"""
        if "latest" in self.aliases:
            return self.get_version("latest")
        if not self.versions:
            return None
        # Return most recently created
        return max(self.versions.values(), key=lambda v: v.created_at)
    
    def get_production(self) -> Optional[ModelVersion]:
        """Get the production version"""
        if "production" in self.aliases:
            return self.get_version("production")
        # Find first production stage version
        for v in self.versions.values():
            if v.stage == ModelStage.PRODUCTION:
                return v
        return None


class ModelRegistry:
    """
    Central registry for model versions.
    
    Features:
    - Register model versions
    - Semantic versioning support
    - Alias management (latest, stable, production)
    - Stage transitions
    - Metrics tracking
    
    Example:
        registry = ModelRegistry()
        
        # Register a new version
        registry.register(
            name="florence2",
            version="1.0.0",
            model_id="microsoft/Florence-2-large",
            description="Initial release",
        )
        
        # Get specific version
        model = registry.load("florence2", version="1.0.0")
        
        # Get latest
        model = registry.load("florence2", version="latest")
        
        # Promote to production
        registry.set_stage("florence2", "1.0.0", ModelStage.PRODUCTION)
    """
    
    def __init__(
        self,
        registry_dir: Optional[Path] = None,
        auto_save: bool = True,
    ):
        """
        Initialize model registry.
        
        Args:
            registry_dir: Directory for registry data
            auto_save: Automatically save changes
        """
        self.registry_dir = Path(registry_dir) if registry_dir else DEFAULT_REGISTRY_DIR
        self.auto_save = auto_save
        
        self._families: Dict[str, ModelFamily] = {}
        self._registry_file = self.registry_dir / "registry.json"
        
        # Create directory and load existing
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._load()
    
    def register(
        self,
        name: str,
        version: str,
        model_id: str,
        description: str = "",
        stage: ModelStage = ModelStage.DEVELOPMENT,
        metrics: Optional[Dict[str, float]] = None,
        tags: Optional[List[str]] = None,
        parameters: Optional[Dict] = None,
        set_as_latest: bool = True,
    ) -> ModelVersion:
        """
        Register a new model version.
        
        Args:
            name: Model family name
            version: Semantic version (e.g., "1.0.0")
            model_id: HuggingFace model ID or path
            description: Version description
            stage: Lifecycle stage
            metrics: Optional evaluation metrics
            tags: Optional tags
            parameters: Optional model parameters
            set_as_latest: Update "latest" alias
            
        Returns:
            ModelVersion object
        """
        # Create family if needed
        if name not in self._families:
            self._families[name] = ModelFamily(name=name)
        
        family = self._families[name]
        
        # Check if version exists
        if version in family.versions:
            logger.warning(f"Version {name}:{version} already exists, updating")
        
        # Create version
        model_version = ModelVersion(
            name=name,
            version=version,
            model_id=model_id,
            stage=stage,
            description=description,
            metrics=metrics or {},
            tags=tags or [],
            parameters=parameters or {},
        )
        
        family.versions[version] = model_version
        
        # Update aliases
        if set_as_latest:
            family.aliases["latest"] = version
        if family.default_version is None:
            family.default_version = version
        
        if self.auto_save:
            self._save()
        
        logger.info(f"Registered model {name}:{version}")
        return model_version
    
    def get_version(
        self,
        name: str,
        version: str = "latest",
    ) -> Optional[ModelVersion]:
        """Get a specific model version"""
        if name not in self._families:
            return None
        return self._families[name].get_version(version)
    
    def get_versions(self, name: str) -> List[ModelVersion]:
        """Get all versions of a model family"""
        if name not in self._families:
            return []
        return list(self._families[name].versions.values())
    
    def get_families(self) -> List[str]:
        """Get all model family names"""
        return list(self._families.keys())
    
    def set_alias(
        self,
        name: str,
        alias: str,
        version: str,
    ):
        """Set an alias for a version"""
        if name not in self._families:
            raise ValueError(f"Model family {name} not found")
        
        family = self._families[name]
        if version not in family.versions:
            raise ValueError(f"Version {version} not found")
        
        family.aliases[alias] = version
        
        if self.auto_save:
            self._save()
        
        logger.info(f"Set alias {name}:{alias} -> {version}")
    
    def set_stage(
        self,
        name: str,
        version: str,
        stage: ModelStage,
    ):
        """Set the stage of a version"""
        model = self.get_version(name, version)
        if not model:
            raise ValueError(f"Model {name}:{version} not found")
        
        old_stage = model.stage
        model.stage = stage
        
        # Update production alias
        if stage == ModelStage.PRODUCTION:
            self.set_alias(name, "production", version)
            self.set_alias(name, "stable", version)
        
        if self.auto_save:
            self._save()
        
        logger.info(f"Changed {name}:{version} stage: {old_stage.value} -> {stage.value}")
    
    def update_metrics(
        self,
        name: str,
        version: str,
        metrics: Dict[str, float],
    ):
        """Update metrics for a version"""
        model = self.get_version(name, version)
        if not model:
            raise ValueError(f"Model {name}:{version} not found")
        
        model.metrics.update(metrics)
        
        if self.auto_save:
            self._save()
    
    def compare_versions(
        self,
        name: str,
        version1: str,
        version2: str,
    ) -> Dict[str, Any]:
        """Compare two versions"""
        v1 = self.get_version(name, version1)
        v2 = self.get_version(name, version2)
        
        if not v1 or not v2:
            raise ValueError("One or both versions not found")
        
        # Compare metrics
        all_metrics = set(v1.metrics.keys()) | set(v2.metrics.keys())
        metric_comparison = {}
        
        for metric in all_metrics:
            val1 = v1.metrics.get(metric)
            val2 = v2.metrics.get(metric)
            if val1 is not None and val2 is not None:
                diff = val2 - val1
                pct = (diff / val1 * 100) if val1 != 0 else 0
                metric_comparison[metric] = {
                    f"{version1}": val1,
                    f"{version2}": val2,
                    "diff": diff,
                    "pct_change": pct,
                }
        
        return {
            "name": name,
            "versions": [version1, version2],
            "metrics": metric_comparison,
            "v1_stage": v1.stage.value,
            "v2_stage": v2.stage.value,
        }
    
    def rollback(
        self,
        name: str,
        to_version: str,
        alias: str = "production",
    ):
        """Rollback an alias to a previous version"""
        if name not in self._families:
            raise ValueError(f"Model family {name} not found")
        
        family = self._families[name]
        if to_version not in family.versions:
            raise ValueError(f"Version {to_version} not found")
        
        old_version = family.aliases.get(alias)
        family.aliases[alias] = to_version
        
        if self.auto_save:
            self._save()
        
        logger.info(f"Rolled back {name}:{alias} from {old_version} to {to_version}")
    
    def load_model(
        self,
        name: str,
        version: str = "latest",
    ) -> Any:
        """Load a model from the registry"""
        model_version = self.get_version(name, version)
        if not model_version:
            raise ValueError(f"Model {name}:{version} not found")
        
        # Use VLM loader
        from .loader import VLMLoader
        loader = VLMLoader()
        
        # Try to load by name first
        try:
            return loader.load(name, **model_version.parameters)
        except:
            # Fall back to model_id
            return loader.load(model_version.model_id, **model_version.parameters)
    
    def _save(self):
        """Save registry to disk"""
        data = {
            name: {
                "name": family.name,
                "versions": {v: ver.to_dict() for v, ver in family.versions.items()},
                "aliases": family.aliases,
                "default_version": family.default_version,
            }
            for name, family in self._families.items()
        }
        
        with open(self._registry_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def _load(self):
        """Load registry from disk"""
        if not self._registry_file.exists():
            return
        
        try:
            with open(self._registry_file, 'r') as f:
                data = json.load(f)
            
            for name, family_data in data.items():
                versions = {
                    v: ModelVersion.from_dict(ver_data)
                    for v, ver_data in family_data.get("versions", {}).items()
                }
                
                self._families[name] = ModelFamily(
                    name=name,
                    versions=versions,
                    aliases=family_data.get("aliases", {}),
                    default_version=family_data.get("default_version"),
                )
        except Exception as e:
            logger.error(f"Failed to load registry: {e}")


# =============================================================================
# GLOBAL REGISTRY
# =============================================================================

_global_registry: Optional[ModelRegistry] = None


def get_registry() -> ModelRegistry:
    """Get or create global model registry"""
    global _global_registry
    if _global_registry is None:
        _global_registry = ModelRegistry()
    return _global_registry


def register_model(
    name: str,
    version: str,
    model_id: str,
    **kwargs,
) -> ModelVersion:
    """Register a model in the global registry"""
    return get_registry().register(name, version, model_id, **kwargs)


def load_model(
    name: str,
    version: str = "latest",
) -> Any:
    """Load a model from the global registry"""
    return get_registry().load_model(name, version)
