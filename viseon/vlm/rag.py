"""
RAG Integration - Image Search and Retrieval

Provides retrieval-augmented generation for VLM:
- Image embedding using CLIP
- Vector database indexing
- Semantic image search
- Context-aware VLM queries
"""

import gc
import hashlib
import json
import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_INDEX_DIR = Path.home() / ".cache" / "viseon" / "rag_index"


@dataclass
class ImageDocument:
    """An image document in the index"""
    id: str
    image_path: str
    embedding: Optional[np.ndarray] = None
    caption: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "image_path": self.image_path,
            "caption": self.caption,
            "metadata": self.metadata,
        }


@dataclass
class SearchResult:
    """Result from image search"""
    document: ImageDocument
    score: float
    rank: int


class ImageEncoder:
    """
    Encodes images into embeddings using CLIP.
    
    Example:
        encoder = ImageEncoder()
        embedding = encoder.encode_image(image)
        text_embedding = encoder.encode_text("a cat")
    """
    
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "auto",
    ):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self._loaded = False
    
    def load(self):
        """Load CLIP model"""
        if self._loaded:
            return
        
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError:
            raise ImportError("CLIP required: pip install transformers")
        
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Loading CLIP: {self.model_name}")
        self._model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self._processor = CLIPProcessor.from_pretrained(self.model_name)
        self._model.eval()
        self._loaded = True
    
    def unload(self):
        """Unload model"""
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
    
    def encode_image(
        self,
        image: Union[Image.Image, str, np.ndarray],
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode an image into embedding vector"""
        self.load()
        
        import torch
        
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Process
        inputs = self._processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            features = self._model.get_image_features(**inputs)
        
        embedding = features.cpu().numpy()[0]
        
        if normalize:
            embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def encode_images(
        self,
        images: List[Union[Image.Image, str]],
        batch_size: int = 8,
    ) -> np.ndarray:
        """Encode multiple images"""
        self.load()
        
        import torch
        
        embeddings = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # Load images
            pil_images = []
            for img in batch:
                if isinstance(img, str):
                    pil_images.append(Image.open(img).convert("RGB"))
                elif isinstance(img, np.ndarray):
                    pil_images.append(Image.fromarray(img).convert("RGB"))
                else:
                    pil_images.append(img)
            
            inputs = self._processor(images=pil_images, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                features = self._model.get_image_features(**inputs)
            
            batch_embeddings = features.cpu().numpy()
            batch_embeddings = batch_embeddings / np.linalg.norm(
                batch_embeddings, axis=1, keepdims=True
            )
            embeddings.append(batch_embeddings)
        
        return np.vstack(embeddings)
    
    def encode_text(
        self,
        text: Union[str, List[str]],
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode text into embedding vector"""
        self.load()
        
        import torch
        
        if isinstance(text, str):
            text = [text]
        
        inputs = self._processor(text=text, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
        
        embeddings = features.cpu().numpy()
        
        if normalize:
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        return embeddings[0] if len(text) == 1 else embeddings
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension"""
        self.load()
        return self._model.config.projection_dim


class VectorIndex:
    """
    Vector index for fast similarity search.
    
    Uses numpy for simple indexing, or FAISS if available.
    
    Example:
        index = VectorIndex(dimension=512)
        index.add(ids, embeddings)
        results = index.search(query_embedding, k=10)
    """
    
    def __init__(
        self,
        dimension: int,
        use_faiss: bool = True,
        index_type: str = "flat",  # or "ivf"
    ):
        self.dimension = dimension
        self.use_faiss = use_faiss
        self.index_type = index_type
        
        self._index = None
        self._ids: List[str] = []
        self._id_to_idx: Dict[str, int] = {}
        
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize the vector index"""
        if self.use_faiss:
            try:
                import faiss
                
                if self.index_type == "flat":
                    self._index = faiss.IndexFlatIP(self.dimension)
                else:
                    # IVF for larger datasets
                    quantizer = faiss.IndexFlatIP(self.dimension)
                    self._index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
                
                self._faiss_available = True
                logger.info(f"Using FAISS index: {self.index_type}")
            except ImportError:
                self.use_faiss = False
                self._faiss_available = False
        
        if not self.use_faiss:
            self._embeddings = np.zeros((0, self.dimension), dtype=np.float32)
            logger.info("Using numpy index")
    
    def add(self, ids: List[str], embeddings: np.ndarray):
        """Add embeddings to index"""
        embeddings = embeddings.astype(np.float32)
        
        if self.use_faiss and self._index is not None:
            import faiss
            
            # Train if needed
            if hasattr(self._index, 'is_trained') and not self._index.is_trained:
                self._index.train(embeddings)
            
            self._index.add(embeddings)
        else:
            self._embeddings = np.vstack([self._embeddings, embeddings])
        
        # Track IDs
        for i, id_ in enumerate(ids):
            self._id_to_idx[id_] = len(self._ids)
            self._ids.append(id_)
    
    def search(
        self,
        query: np.ndarray,
        k: int = 10,
    ) -> List[Tuple[str, float]]:
        """Search for similar vectors"""
        query = query.astype(np.float32).reshape(1, -1)
        
        if self.use_faiss and self._index is not None:
            scores, indices = self._index.search(query, k)
            results = [
                (self._ids[idx], float(score))
                for idx, score in zip(indices[0], scores[0])
                if idx < len(self._ids) and idx >= 0
            ]
        else:
            # Numpy cosine similarity
            scores = np.dot(self._embeddings, query.T).flatten()
            top_k = np.argsort(scores)[::-1][:k]
            results = [(self._ids[idx], float(scores[idx])) for idx in top_k]
        
        return results
    
    def __len__(self) -> int:
        return len(self._ids)
    
    def save(self, path: str):
        """Save index to disk"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save IDs
        with open(path / "ids.json", 'w') as f:
            json.dump(self._ids, f)
        
        # Save index
        if self.use_faiss and self._index is not None:
            import faiss
            faiss.write_index(self._index, str(path / "index.faiss"))
        else:
            np.save(path / "embeddings.npy", self._embeddings)
    
    @classmethod
    def load(cls, path: str) -> "VectorIndex":
        """Load index from disk"""
        path = Path(path)
        
        # Load IDs
        with open(path / "ids.json", 'r') as f:
            ids = json.load(f)
        
        # Check for FAISS
        if (path / "index.faiss").exists():
            try:
                import faiss
                index = faiss.read_index(str(path / "index.faiss"))
                dimension = index.d
                obj = cls(dimension, use_faiss=True)
                obj._index = index
                obj._ids = ids
                obj._id_to_idx = {id_: i for i, id_ in enumerate(ids)}
                return obj
            except ImportError:
                pass
        
        # Numpy fallback
        embeddings = np.load(path / "embeddings.npy")
        dimension = embeddings.shape[1]
        obj = cls(dimension, use_faiss=False)
        obj._embeddings = embeddings
        obj._ids = ids
        obj._id_to_idx = {id_: i for i, id_ in enumerate(ids)}
        return obj


class ImageRAG:
    """
    Retrieval-Augmented Generation for VLM.
    
    Index images, search by text or image, and use retrieved context
    for better VLM responses.
    
    Example:
        rag = ImageRAG()
        
        # Index images
        rag.index_folder("images/")
        
        # Text search
        results = rag.search("a red car", k=5)
        for r in results:
            print(f"{r.score:.3f}: {r.document.image_path}")
        
        # Image search
        results = rag.search_by_image(query_image, k=5)
        
        # RAG query
        answer = rag.query(image, "What is similar to this?")
    """
    
    def __init__(
        self,
        index_dir: Optional[Path] = None,
        encoder: Optional[ImageEncoder] = None,
        vlm_model: Optional[Any] = None,
    ):
        self.index_dir = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
        self.encoder = encoder or ImageEncoder()
        self.vlm_model = vlm_model
        
        self._documents: Dict[str, ImageDocument] = {}
        self._index: Optional[VectorIndex] = None
        
        self.index_dir.mkdir(parents=True, exist_ok=True)
    
    def index_folder(
        self,
        folder: str,
        extensions: List[str] = [".jpg", ".jpeg", ".png", ".webp"],
        batch_size: int = 8,
        generate_captions: bool = False,
    ) -> int:
        """
        Index all images in a folder.
        
        Returns number of images indexed.
        """
        folder = Path(folder)
        image_paths = []
        
        for ext in extensions:
            image_paths.extend(folder.glob(f"*{ext}"))
            image_paths.extend(folder.glob(f"*{ext.upper()}"))
        
        image_paths = sorted(set(str(p) for p in image_paths))
        
        return self.index_images(
            image_paths,
            batch_size=batch_size,
            generate_captions=generate_captions,
        )
    
    def index_images(
        self,
        image_paths: List[str],
        batch_size: int = 8,
        generate_captions: bool = False,
    ) -> int:
        """Index a list of images"""
        logger.info(f"Indexing {len(image_paths)} images...")
        
        # Generate embeddings
        embeddings = self.encoder.encode_images(image_paths, batch_size=batch_size)
        
        # Create documents
        ids = []
        for i, path in enumerate(image_paths):
            doc_id = hashlib.md5(path.encode()).hexdigest()[:12]
            
            caption = None
            if generate_captions and self.vlm_model:
                try:
                    img = Image.open(path).convert("RGB")
                    result = self.vlm_model.caption(img)
                    caption = result.caption or result.text
                except:
                    pass
            
            doc = ImageDocument(
                id=doc_id,
                image_path=path,
                embedding=embeddings[i],
                caption=caption,
            )
            self._documents[doc_id] = doc
            ids.append(doc_id)
        
        # Create/update index
        if self._index is None:
            self._index = VectorIndex(embeddings.shape[1])
        
        self._index.add(ids, embeddings)
        
        # Save
        self.save()
        
        logger.info(f"Indexed {len(ids)} images")
        return len(ids)
    
    def search(
        self,
        query: str,
        k: int = 10,
    ) -> List[SearchResult]:
        """Search by text query"""
        if self._index is None or len(self._index) == 0:
            return []
        
        query_embedding = self.encoder.encode_text(query)
        results = self._index.search(query_embedding, k)
        
        return [
            SearchResult(
                document=self._documents[id_],
                score=score,
                rank=i,
            )
            for i, (id_, score) in enumerate(results)
            if id_ in self._documents
        ]
    
    def search_by_image(
        self,
        image: Union[Image.Image, str, np.ndarray],
        k: int = 10,
    ) -> List[SearchResult]:
        """Search by image query"""
        if self._index is None or len(self._index) == 0:
            return []
        
        query_embedding = self.encoder.encode_image(image)
        results = self._index.search(query_embedding, k)
        
        return [
            SearchResult(
                document=self._documents[id_],
                score=score,
                rank=i,
            )
            for i, (id_, score) in enumerate(results)
            if id_ in self._documents
        ]
    
    def query(
        self,
        image: Union[Image.Image, str, np.ndarray],
        question: str,
        k: int = 3,
        include_similar: bool = True,
    ) -> str:
        """
        RAG query: retrieve similar images and use as context.
        
        Args:
            image: Query image
            question: Question to answer
            k: Number of similar images to retrieve
            include_similar: Include similar image context
            
        Returns:
            VLM response with RAG context
        """
        if not self.vlm_model:
            raise ValueError("VLM model required for query")
        
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        
        # Get similar images
        context = ""
        if include_similar and self._index and len(self._index) > 0:
            similar = self.search_by_image(image, k=k)
            if similar:
                context = "Similar images in the database:\n"
                for r in similar:
                    if r.document.caption:
                        context += f"- {r.document.caption}\n"
                    else:
                        context += f"- Image: {Path(r.document.image_path).name}\n"
                context += "\n"
        
        # Build prompt
        full_prompt = f"{context}Question: {question}"
        
        # Query VLM
        result = self.vlm_model.query(image, full_prompt)
        return result.answer or result.text
    
    def save(self):
        """Save index and documents"""
        # Save documents
        docs_data = {id_: doc.to_dict() for id_, doc in self._documents.items()}
        with open(self.index_dir / "documents.json", 'w') as f:
            json.dump(docs_data, f)
        
        # Save index
        if self._index:
            self._index.save(self.index_dir / "vector_index")
    
    @classmethod
    def load(cls, index_dir: str) -> "ImageRAG":
        """Load from disk"""
        index_dir = Path(index_dir)
        
        rag = cls(index_dir=index_dir)
        
        # Load documents
        docs_path = index_dir / "documents.json"
        if docs_path.exists():
            with open(docs_path, 'r') as f:
                docs_data = json.load(f)
            rag._documents = {
                id_: ImageDocument(**data) for id_, data in docs_data.items()
            }
        
        # Load index
        index_path = index_dir / "vector_index"
        if index_path.exists():
            rag._index = VectorIndex.load(index_path)
        
        return rag
    
    def __len__(self) -> int:
        return len(self._documents)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_image_rag(
    index_dir: Optional[str] = None,
    vlm_model: Optional[Any] = None,
) -> ImageRAG:
    """Create an ImageRAG instance"""
    return ImageRAG(
        index_dir=Path(index_dir) if index_dir else None,
        vlm_model=vlm_model,
    )


def search_images(
    query: str,
    index_dir: Optional[str] = None,
    k: int = 10,
) -> List[SearchResult]:
    """Quick image search"""
    rag = ImageRAG.load(index_dir or str(DEFAULT_INDEX_DIR))
    return rag.search(query, k=k)


def index_folder(
    folder: str,
    index_dir: Optional[str] = None,
    generate_captions: bool = False,
) -> int:
    """Quick folder indexing"""
    rag = ImageRAG(index_dir=Path(index_dir) if index_dir else None)
    return rag.index_folder(folder, generate_captions=generate_captions)
