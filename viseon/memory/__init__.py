"""
Visual Memory System

Provides persistent memory for vision operations:
- Screen state storage with SQLite backend
- CLIP embeddings for semantic search
- State comparison and change detection
- Workflow/transition tracking

Enables the thinking model to maintain context across tool calls.
"""

import gc
import hashlib
import json
import logging
import pickle
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_DIR = Path.home() / ".cache" / "viseon" / "memory"
DEFAULT_MAX_STATES = 1000  # Maximum states to keep
DEFAULT_MAX_AGE_DAYS = 7  # Auto-cleanup older states


@dataclass
class ScreenState:
    """A stored screen state"""
    id: str
    timestamp: float
    image_hash: str
    description: Optional[str] = None
    app_name: Optional[str] = None
    window_title: Optional[str] = None
    embedding: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    thumbnail_path: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "image_hash": self.image_hash,
            "description": self.description,
            "app_name": self.app_name,
            "window_title": self.window_title,
            "metadata": self.metadata,
            "thumbnail_path": self.thumbnail_path,
        }
    
    @classmethod
    def from_row(cls, row: tuple) -> "ScreenState":
        """Create from database row"""
        return cls(
            id=row[0],
            timestamp=row[1],
            image_hash=row[2],
            description=row[3],
            app_name=row[4],
            window_title=row[5],
            metadata=json.loads(row[6]) if row[6] else {},
            thumbnail_path=row[7],
            embedding=None,  # Load separately if needed
        )


@dataclass
class StateTransition:
    """A transition between screen states"""
    from_state_id: str
    to_state_id: str
    timestamp: float
    action: Optional[str] = None  # What action caused this transition
    duration_ms: float = 0.0


@dataclass
class MemorySearchResult:
    """Result from memory search"""
    state: ScreenState
    similarity: float
    rank: int


class ScreenStateRegistry:
    """
    Persistent storage for screen states.
    
    Uses SQLite for metadata and file system for images/embeddings.
    
    Example:
        registry = ScreenStateRegistry()
        
        # Store current screen
        state_id = registry.store(image, description="Login page")
        
        # Get recent states
        recent = registry.get_recent(5)
        
        # Search by description
        results = registry.search("login", limit=3)
    """
    
    def __init__(
        self,
        memory_dir: Optional[Path] = None,
        max_states: int = DEFAULT_MAX_STATES,
        max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    ):
        self.memory_dir = Path(memory_dir) if memory_dir else DEFAULT_MEMORY_DIR
        self.max_states = max_states
        self.max_age_days = max_age_days
        
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        (self.memory_dir / "thumbnails").mkdir(exist_ok=True)
        (self.memory_dir / "embeddings").mkdir(exist_ok=True)
        
        self.db_path = self.memory_dir / "states.db"
        self._init_db()
    
    def _init_db(self):
        """Initialize SQLite database"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS screen_states (
                    id TEXT PRIMARY KEY,
                    timestamp REAL,
                    image_hash TEXT,
                    description TEXT,
                    app_name TEXT,
                    window_title TEXT,
                    metadata TEXT,
                    thumbnail_path TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_state_id TEXT,
                    to_state_id TEXT,
                    timestamp REAL,
                    action TEXT,
                    duration_ms REAL,
                    FOREIGN KEY (from_state_id) REFERENCES screen_states(id),
                    FOREIGN KEY (to_state_id) REFERENCES screen_states(id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp ON screen_states(timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_hash ON screen_states(image_hash)
            """)
            conn.commit()
    
    def store(
        self,
        image: Image.Image,
        description: Optional[str] = None,
        app_name: Optional[str] = None,
        window_title: Optional[str] = None,
        embedding: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
    ) -> str:
        """
        Store a screen state.
        
        Args:
            image: Screen image
            description: What's on screen
            app_name: Application name
            window_title: Window title
            embedding: CLIP embedding
            metadata: Additional metadata
            
        Returns:
            State ID
        """
        timestamp = time.time()
        
        # Generate image hash
        image_bytes = image.tobytes()
        image_hash = hashlib.md5(image_bytes).hexdigest()
        
        # Check for duplicate (same hash within last 5 seconds)
        existing = self._get_by_hash_recent(image_hash, 5.0)
        if existing:
            return existing.id
        
        # Generate ID
        state_id = f"state_{int(timestamp * 1000)}_{image_hash[:8]}"
        
        # Save thumbnail (256px)
        thumb = image.copy()
        thumb.thumbnail((256, 256))
        thumb_path = self.memory_dir / "thumbnails" / f"{state_id}.jpg"
        thumb.save(thumb_path, "JPEG", quality=80)
        
        # Save embedding if provided
        if embedding is not None:
            emb_path = self.memory_dir / "embeddings" / f"{state_id}.npy"
            np.save(emb_path, embedding)
        
        # Store in database
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO screen_states 
                (id, timestamp, image_hash, description, app_name, window_title, metadata, thumbnail_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                state_id,
                timestamp,
                image_hash,
                description,
                app_name,
                window_title,
                json.dumps(metadata) if metadata else None,
                str(thumb_path),
            ))
            conn.commit()
        
        # Cleanup old states
        self._cleanup()
        
        return state_id
    
    def get(self, state_id: str) -> Optional[ScreenState]:
        """Get a specific state by ID"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM screen_states WHERE id = ?", (state_id,)
            )
            row = cursor.fetchone()
            if row:
                return ScreenState.from_row(row)
        return None
    
    def get_recent(self, limit: int = 10) -> List[ScreenState]:
        """Get most recent states"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT * FROM screen_states ORDER BY timestamp DESC LIMIT ?",
                (limit,)
            )
            return [ScreenState.from_row(row) for row in cursor.fetchall()]
    
    def get_previous(self) -> Optional[ScreenState]:
        """Get the most recent state"""
        recent = self.get_recent(1)
        return recent[0] if recent else None
    
    def search_by_description(
        self,
        query: str,
        limit: int = 10,
    ) -> List[ScreenState]:
        """Search states by description (text matching)"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT * FROM screen_states 
                WHERE description LIKE ? 
                ORDER BY timestamp DESC LIMIT ?
            """, (f"%{query}%", limit))
            return [ScreenState.from_row(row) for row in cursor.fetchall()]
    
    def search_by_app(
        self,
        app_name: str,
        limit: int = 10,
    ) -> List[ScreenState]:
        """Search states by application name"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT * FROM screen_states 
                WHERE app_name LIKE ? 
                ORDER BY timestamp DESC LIMIT ?
            """, (f"%{app_name}%", limit))
            return [ScreenState.from_row(row) for row in cursor.fetchall()]
    
    def get_thumbnail(self, state_id: str) -> Optional[Image.Image]:
        """Get thumbnail for a state"""
        state = self.get(state_id)
        if state and state.thumbnail_path:
            path = Path(state.thumbnail_path)
            if path.exists():
                return Image.open(path)
        return None
    
    def get_embedding(self, state_id: str) -> Optional[np.ndarray]:
        """Get embedding for a state"""
        emb_path = self.memory_dir / "embeddings" / f"{state_id}.npy"
        if emb_path.exists():
            return np.load(emb_path)
        return None
    
    def record_transition(
        self,
        from_state_id: str,
        to_state_id: str,
        action: Optional[str] = None,
        duration_ms: float = 0.0,
    ):
        """Record a transition between states"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO transitions (from_state_id, to_state_id, timestamp, action, duration_ms)
                VALUES (?, ?, ?, ?, ?)
            """, (from_state_id, to_state_id, time.time(), action, duration_ms))
            conn.commit()
    
    def get_transitions(
        self,
        state_id: str,
        direction: str = "from",  # "from", "to", "both"
        limit: int = 10,
    ) -> List[StateTransition]:
        """Get transitions for a state"""
        with sqlite3.connect(self.db_path) as conn:
            if direction == "from":
                query = "SELECT * FROM transitions WHERE from_state_id = ? ORDER BY timestamp DESC LIMIT ?"
            elif direction == "to":
                query = "SELECT * FROM transitions WHERE to_state_id = ? ORDER BY timestamp DESC LIMIT ?"
            else:
                query = "SELECT * FROM transitions WHERE from_state_id = ? OR to_state_id = ? ORDER BY timestamp DESC LIMIT ?"
            
            if direction == "both":
                cursor = conn.execute(query, (state_id, state_id, limit))
            else:
                cursor = conn.execute(query, (state_id, limit))
            
            return [
                StateTransition(
                    from_state_id=row[1],
                    to_state_id=row[2],
                    timestamp=row[3],
                    action=row[4],
                    duration_ms=row[5],
                )
                for row in cursor.fetchall()
            ]
    
    def count(self) -> int:
        """Count total states"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM screen_states")
            return cursor.fetchone()[0]
    
    def _get_by_hash_recent(
        self,
        image_hash: str,
        seconds: float,
    ) -> Optional[ScreenState]:
        """Get state with same hash from recent time"""
        cutoff = time.time() - seconds
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT * FROM screen_states 
                WHERE image_hash = ? AND timestamp > ?
                ORDER BY timestamp DESC LIMIT 1
            """, (image_hash, cutoff))
            row = cursor.fetchone()
            if row:
                return ScreenState.from_row(row)
        return None
    
    def _cleanup(self):
        """Cleanup old states"""
        # Remove old states
        cutoff_age = time.time() - (self.max_age_days * 86400)
        
        with sqlite3.connect(self.db_path) as conn:
            # Get old state IDs
            cursor = conn.execute(
                "SELECT id, thumbnail_path FROM screen_states WHERE timestamp < ?",
                (cutoff_age,)
            )
            old_states = cursor.fetchall()
            
            # Delete files
            for state_id, thumb_path in old_states:
                if thumb_path:
                    Path(thumb_path).unlink(missing_ok=True)
                emb_path = self.memory_dir / "embeddings" / f"{state_id}.npy"
                emb_path.unlink(missing_ok=True)
            
            # Delete from database
            conn.execute("DELETE FROM screen_states WHERE timestamp < ?", (cutoff_age,))
            
            # Also enforce max count
            if self.count() > self.max_states:
                excess = self.count() - self.max_states
                cursor = conn.execute(
                    "SELECT id, thumbnail_path FROM screen_states ORDER BY timestamp ASC LIMIT ?",
                    (excess,)
                )
                for state_id, thumb_path in cursor.fetchall():
                    if thumb_path:
                        Path(thumb_path).unlink(missing_ok=True)
                    emb_path = self.memory_dir / "embeddings" / f"{state_id}.npy"
                    emb_path.unlink(missing_ok=True)
                
                conn.execute(f"""
                    DELETE FROM screen_states WHERE id IN (
                        SELECT id FROM screen_states ORDER BY timestamp ASC LIMIT {excess}
                    )
                """)
            
            conn.commit()
    
    def clear(self):
        """Clear all states"""
        # Delete all files
        for f in (self.memory_dir / "thumbnails").glob("*"):
            f.unlink(missing_ok=True)
        for f in (self.memory_dir / "embeddings").glob("*"):
            f.unlink(missing_ok=True)
        
        # Clear database
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM screen_states")
            conn.execute("DELETE FROM transitions")
            conn.commit()


class SemanticMemory:
    """
    Semantic search across screen states using CLIP embeddings.
    
    Example:
        memory = SemanticMemory()
        
        # Store with auto-embedding
        memory.store(image, description="Gmail inbox")
        
        # Search by text
        results = memory.search("email compose window")
        
        # Search by image
        results = memory.search_by_image(query_image)
    """
    
    def __init__(
        self,
        registry: Optional[ScreenStateRegistry] = None,
        clip_model: str = "openai/clip-vit-base-patch32",
    ):
        self.registry = registry or ScreenStateRegistry()
        self.clip_model = clip_model
        
        self._encoder = None
        self._index: Optional[np.ndarray] = None
        self._index_ids: List[str] = []
    
    def _get_encoder(self):
        """Get or create CLIP encoder"""
        if self._encoder is None:
            from ..vlm.rag import ImageEncoder
            self._encoder = ImageEncoder(model_name=self.clip_model)
        return self._encoder
    
    def store(
        self,
        image: Image.Image,
        description: Optional[str] = None,
        app_name: Optional[str] = None,
        **metadata,
    ) -> str:
        """Store screen with auto-embedding"""
        encoder = self._get_encoder()
        embedding = encoder.encode_image(image)
        
        state_id = self.registry.store(
            image=image,
            description=description,
            app_name=app_name,
            embedding=embedding,
            metadata=metadata,
        )
        
        # Update in-memory index
        if self._index is not None:
            self._index = np.vstack([self._index, embedding.reshape(1, -1)])
            self._index_ids.append(state_id)
        
        return state_id
    
    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> List[MemorySearchResult]:
        """Search by text query"""
        encoder = self._get_encoder()
        query_emb = encoder.encode_text(query)
        
        return self._search_by_embedding(query_emb, limit)
    
    def search_by_image(
        self,
        image: Image.Image,
        limit: int = 5,
    ) -> List[MemorySearchResult]:
        """Search by image similarity"""
        encoder = self._get_encoder()
        query_emb = encoder.encode_image(image)
        
        return self._search_by_embedding(query_emb, limit)
    
    def _search_by_embedding(
        self,
        query_emb: np.ndarray,
        limit: int,
    ) -> List[MemorySearchResult]:
        """Search using embedding"""
        self._ensure_index()
        
        if self._index is None or len(self._index) == 0:
            return []
        
        # Compute similarities
        query_emb = query_emb.reshape(1, -1)
        similarities = np.dot(self._index, query_emb.T).flatten()
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:limit]
        
        results = []
        for rank, idx in enumerate(top_indices):
            state = self.registry.get(self._index_ids[idx])
            if state:
                results.append(MemorySearchResult(
                    state=state,
                    similarity=float(similarities[idx]),
                    rank=rank,
                ))
        
        return results
    
    def _ensure_index(self):
        """Build in-memory index from stored embeddings"""
        if self._index is not None:
            return
        
        embeddings = []
        ids = []
        
        # Load all embeddings
        emb_dir = self.registry.memory_dir / "embeddings"
        for emb_file in emb_dir.glob("*.npy"):
            state_id = emb_file.stem
            emb = np.load(emb_file)
            embeddings.append(emb)
            ids.append(state_id)
        
        if embeddings:
            self._index = np.vstack(embeddings)
            self._index_ids = ids
        else:
            self._index = np.array([])
            self._index_ids = []
    
    def rebuild_index(self):
        """Force rebuild index"""
        self._index = None
        self._index_ids = []
        self._ensure_index()


class StateComparator:
    """
    Compare screen states to detect changes.
    
    Example:
        comparator = StateComparator()
        
        # Compare current vs previous
        changes = comparator.compare(current_image, previous_image)
        
        # Detect specific change types
        has_popup = comparator.detect_popup(current_image, previous_image)
    """
    
    def __init__(self):
        self._vlm = None
    
    def _get_vlm(self):
        """Get VLM for analysis"""
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def compare(
        self,
        current: Image.Image,
        previous: Image.Image,
        detailed: bool = True,
    ) -> Dict[str, Any]:
        """
        Compare two screen states.
        
        Returns:
            Dict with change information
        """
        # Compute pixel difference
        curr_arr = np.array(current.resize((512, 512)))
        prev_arr = np.array(previous.resize((512, 512)))
        
        diff = np.abs(curr_arr.astype(float) - prev_arr.astype(float))
        change_mask = (diff > 30).any(axis=2)
        change_pct = change_mask.mean() * 100
        
        # Find changed regions
        changed_regions = []
        if change_pct > 1.0:
            # Simple region detection
            rows_changed = np.any(change_mask, axis=1)
            cols_changed = np.any(change_mask, axis=0)
            
            if rows_changed.any() and cols_changed.any():
                y_start = np.argmax(rows_changed)
                y_end = len(rows_changed) - np.argmax(rows_changed[::-1])
                x_start = np.argmax(cols_changed)
                x_end = len(cols_changed) - np.argmax(cols_changed[::-1])
                
                # Scale back to original size
                scale_x = current.width / 512
                scale_y = current.height / 512
                
                changed_regions.append({
                    "x": int(x_start * scale_x),
                    "y": int(y_start * scale_y),
                    "width": int((x_end - x_start) * scale_x),
                    "height": int((y_end - y_start) * scale_y),
                })
        
        result = {
            "changed": change_pct > 1.0,
            "change_percentage": round(change_pct, 2),
            "changed_regions": changed_regions,
        }
        
        # Detailed VLM analysis
        if detailed and change_pct > 1.0:
            vlm = self._get_vlm()
            analysis = vlm.query(
                current,
                "Compare this screen to its previous state and describe what changed. Be specific about UI elements that appeared, disappeared, or changed."
            )
            result["description"] = analysis.answer or analysis.text
        
        return result
    
    def detect_popup(
        self,
        current: Image.Image,
        previous: Image.Image,
    ) -> Dict[str, Any]:
        """Detect if a popup/dialog appeared"""
        vlm = self._get_vlm()
        result = vlm.query(
            current,
            "Is there a popup, dialog, modal, or overlay visible on this screen? If yes, describe it. If no, say 'No popup detected'."
        )
        
        text = result.answer or result.text
        has_popup = "no popup" not in text.lower()
        
        return {
            "has_popup": has_popup,
            "description": text if has_popup else None,
        }
    
    def is_loading(self, image: Image.Image) -> Dict[str, Any]:
        """Check if screen shows loading state"""
        vlm = self._get_vlm()
        result = vlm.query(
            image,
            "Is this screen showing a loading state? Look for spinners, progress bars, 'Loading...' text, or skeleton placeholders."
        )
        
        text = result.answer or result.text
        is_loading = any(word in text.lower() for word in ["yes", "loading", "spinner", "progress"])
        
        return {
            "is_loading": is_loading,
            "description": text,
        }


# =============================================================================
# MEMORY TOOLS (for LLM calling)
# =============================================================================

MEMORY_TOOLS = [
    {
        "name": "remember_screen",
        "description": "Store the current screen in memory with a description. Use this to save important screens for later reference.",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Brief description of what's on screen (e.g., 'Gmail compose window', 'Login page')"
                },
                "app_name": {
                    "type": "string",
                    "description": "Name of the application (optional)"
                }
            },
            "required": ["description"]
        }
    },
    {
        "name": "recall_screen",
        "description": "Search memory for a previously seen screen by description.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Description of the screen to find"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results to return",
                    "default": 3
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "what_changed",
        "description": "Compare current screen to the previous stored state and describe changes.",
        "parameters": {
            "type": "object",
            "properties": {
                "detailed": {
                    "type": "boolean",
                    "description": "Include detailed analysis",
                    "default": True
                }
            },
            "required": []
        }
    },
    {
        "name": "get_recent_screens",
        "description": "Get list of recently stored screens.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Number of recent screens",
                    "default": 5
                }
            },
            "required": []
        }
    },
    {
        "name": "find_similar_screen",
        "description": "Find screens visually similar to the current one.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum results",
                    "default": 3
                }
            },
            "required": []
        }
    },
]


def get_memory_tool_definitions() -> List[Dict]:
    """Get memory tool definitions for LLM"""
    return MEMORY_TOOLS


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_registry: Optional[ScreenStateRegistry] = None
_semantic_memory: Optional[SemanticMemory] = None
_comparator: Optional[StateComparator] = None


def get_registry() -> ScreenStateRegistry:
    """Get or create global registry"""
    global _registry
    if _registry is None:
        _registry = ScreenStateRegistry()
    return _registry


def get_semantic_memory() -> SemanticMemory:
    """Get or create global semantic memory"""
    global _semantic_memory
    if _semantic_memory is None:
        _semantic_memory = SemanticMemory(get_registry())
    return _semantic_memory


def get_comparator() -> StateComparator:
    """Get or create global comparator"""
    global _comparator
    if _comparator is None:
        _comparator = StateComparator()
    return _comparator


def remember(
    image: Image.Image,
    description: str,
    **metadata,
) -> str:
    """Quick store in memory"""
    return get_semantic_memory().store(image, description, **metadata)


def recall(query: str, limit: int = 3) -> List[MemorySearchResult]:
    """Quick search in memory"""
    return get_semantic_memory().search(query, limit)


def what_changed(
    current: Image.Image,
    previous: Optional[Image.Image] = None,
) -> Dict[str, Any]:
    """Quick comparison"""
    if previous is None:
        # Get previous from registry
        prev_state = get_registry().get_previous()
        if prev_state and prev_state.thumbnail_path:
            previous = Image.open(prev_state.thumbnail_path)
        else:
            return {"changed": False, "reason": "No previous state"}
    
    return get_comparator().compare(current, previous)
