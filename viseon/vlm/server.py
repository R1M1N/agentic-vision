"""
Cloud Deployment - FastAPI Server

Production-ready API server for VLM models:
- RESTful API endpoints
- WebSocket streaming
- Request queuing
- Health checks
"""

import asyncio
import base64
import gc
import io
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from PIL import Image

# Conditional imports
try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

logger = logging.getLogger(__name__)


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

if FASTAPI_AVAILABLE:
    class TaskType(str, Enum):
        QUERY = "query"
        CAPTION = "caption"
        DETECT = "detect"
        OCR = "ocr"
        GROUND = "ground"
    
    class InferenceRequest(BaseModel):
        """Request for inference"""
        image: Optional[str] = Field(None, description="Base64 encoded image")
        image_url: Optional[str] = Field(None, description="Image URL")
        prompt: str = Field("", description="Prompt/query")
        task: TaskType = Field(TaskType.QUERY, description="Task type")
        model: str = Field("moondream3", description="Model to use")
        stream: bool = Field(False, description="Enable streaming")
        
        class Config:
            json_schema_extra = {
                "example": {
                    "image": "base64_encoded_image_data",
                    "prompt": "What is in this image?",
                    "task": "query",
                    "model": "moondream3",
                }
            }
    
    class InferenceResponse(BaseModel):
        """Response from inference"""
        request_id: str
        status: str
        result: Optional[Any] = None
        error: Optional[str] = None
        processing_time: float
        model: str
    
    class HealthResponse(BaseModel):
        """Health check response"""
        status: str
        version: str
        models_loaded: List[str]
        gpu_available: bool
        vram_used_gb: float
    
    class BatchRequest(BaseModel):
        """Batch inference request"""
        items: List[InferenceRequest]
        model: str = "moondream3"


# =============================================================================
# API SERVER
# =============================================================================

class VLMServer:
    """
    FastAPI server for VLM inference.
    
    Example:
        server = VLMServer(models=["moondream3", "florence2"])
        server.run(host="0.0.0.0", port=8000)
    """
    
    def __init__(
        self,
        models: Optional[List[str]] = None,
        default_model: str = "moondream3",
        max_vram_gb: float = 12.0,
        enable_cors: bool = True,
    ):
        if not FASTAPI_AVAILABLE:
            raise ImportError("FastAPI required: pip install fastapi uvicorn python-multipart")
        
        self.models_to_load = models or [default_model]
        self.default_model = default_model
        self.max_vram_gb = max_vram_gb
        self.enable_cors = enable_cors
        
        self._cache = None
        self._loaded_models: Dict[str, Any] = {}
        
        self.app = self._create_app()
    
    def _create_app(self) -> "FastAPI":
        """Create FastAPI application"""
        
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            # Startup
            logger.info("Starting VLM Server...")
            await self._load_models()
            yield
            # Shutdown
            logger.info("Shutting down VLM Server...")
            await self._unload_models()
        
        app = FastAPI(
            title="Viseon VLM API",
            description="Vision Language Model API Server",
            version="1.0.0",
            lifespan=lifespan,
        )
        
        if self.enable_cors:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=["*"],
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )
        
        # Register routes
        self._register_routes(app)
        
        return app
    
    def _register_routes(self, app: "FastAPI"):
        """Register API routes"""
        
        @app.get("/health", response_model=HealthResponse)
        async def health():
            """Health check endpoint"""
            gpu_available = False
            vram_used = 0.0
            
            try:
                import torch
                gpu_available = torch.cuda.is_available()
                if gpu_available:
                    vram_used = torch.cuda.memory_allocated() / 1e9
            except:
                pass
            
            return HealthResponse(
                status="healthy",
                version="1.0.0",
                models_loaded=list(self._loaded_models.keys()),
                gpu_available=gpu_available,
                vram_used_gb=vram_used,
            )
        
        @app.get("/models")
        async def list_models():
            """List available models"""
            from .loader import get_available_models
            return {
                "available": get_available_models(),
                "loaded": list(self._loaded_models.keys()),
                "default": self.default_model,
            }
        
        @app.post("/infer", response_model=InferenceResponse)
        async def infer(request: InferenceRequest):
            """Run inference on an image"""
            request_id = str(uuid.uuid4())[:8]
            start_time = time.time()
            
            try:
                # Load image
                image = await self._load_image(request)
                
                # Get model
                model = self._get_model(request.model)
                
                # Run inference
                result = await self._run_inference(
                    model, image, request.prompt, request.task.value
                )
                
                return InferenceResponse(
                    request_id=request_id,
                    status="success",
                    result=result,
                    processing_time=time.time() - start_time,
                    model=request.model,
                )
            except Exception as e:
                logger.error(f"Inference error: {e}")
                return InferenceResponse(
                    request_id=request_id,
                    status="error",
                    error=str(e),
                    processing_time=time.time() - start_time,
                    model=request.model,
                )
        
        @app.post("/infer/upload", response_model=InferenceResponse)
        async def infer_upload(
            file: UploadFile = File(...),
            prompt: str = Form(""),
            task: str = Form("query"),
            model: str = Form("moondream3"),
        ):
            """Inference with file upload"""
            request_id = str(uuid.uuid4())[:8]
            start_time = time.time()
            
            try:
                # Read file
                contents = await file.read()
                image = Image.open(io.BytesIO(contents)).convert("RGB")
                
                # Get model
                vlm_model = self._get_model(model)
                
                # Run inference
                result = await self._run_inference(vlm_model, image, prompt, task)
                
                return InferenceResponse(
                    request_id=request_id,
                    status="success",
                    result=result,
                    processing_time=time.time() - start_time,
                    model=model,
                )
            except Exception as e:
                logger.error(f"Inference error: {e}")
                return InferenceResponse(
                    request_id=request_id,
                    status="error",
                    error=str(e),
                    processing_time=time.time() - start_time,
                    model=model,
                )
        
        @app.post("/batch")
        async def batch_infer(request: BatchRequest):
            """Batch inference"""
            results = []
            model = self._get_model(request.model)
            
            for i, item in enumerate(request.items):
                start_time = time.time()
                try:
                    image = await self._load_image(item)
                    result = await self._run_inference(
                        model, image, item.prompt, item.task.value
                    )
                    results.append({
                        "index": i,
                        "status": "success",
                        "result": result,
                        "processing_time": time.time() - start_time,
                    })
                except Exception as e:
                    results.append({
                        "index": i,
                        "status": "error",
                        "error": str(e),
                        "processing_time": time.time() - start_time,
                    })
            
            return {"results": results, "total": len(results)}
        
        @app.websocket("/ws/stream")
        async def websocket_stream(websocket: WebSocket):
            """WebSocket for streaming inference"""
            await websocket.accept()
            
            try:
                while True:
                    data = await websocket.receive_json()
                    
                    # Parse request
                    prompt = data.get("prompt", "")
                    task = data.get("task", "query")
                    model_name = data.get("model", self.default_model)
                    image_data = data.get("image")
                    
                    if not image_data:
                        await websocket.send_json({"error": "No image provided"})
                        continue
                    
                    # Decode image
                    image_bytes = base64.b64decode(image_data)
                    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    
                    # Get model
                    model = self._get_model(model_name)
                    
                    # Stream results
                    start_time = time.time()
                    result = await self._run_inference(model, image, prompt, task)
                    
                    # Send result
                    await websocket.send_json({
                        "status": "complete",
                        "result": result,
                        "processing_time": time.time() - start_time,
                    })
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
            finally:
                await websocket.close()
    
    async def _load_models(self):
        """Load models on startup"""
        from .cache import ModelCache
        
        self._cache = ModelCache(max_vram_gb=self.max_vram_gb, max_models=len(self.models_to_load))
        
        for model_name in self.models_to_load:
            try:
                model = self._cache.get_or_load(model_name)
                self._loaded_models[model_name] = model
                logger.info(f"Loaded model: {model_name}")
            except Exception as e:
                logger.error(f"Failed to load {model_name}: {e}")
    
    async def _unload_models(self):
        """Unload models on shutdown"""
        if self._cache:
            self._cache.unload_all()
        self._loaded_models.clear()
        gc.collect()
    
    def _get_model(self, name: str):
        """Get a model by name"""
        if name in self._loaded_models:
            return self._loaded_models[name]
        
        # Try to load
        if self._cache:
            model = self._cache.get_or_load(name)
            self._loaded_models[name] = model
            return model
        
        raise HTTPException(status_code=404, detail=f"Model not found: {name}")
    
    async def _load_image(self, request: "InferenceRequest") -> Image.Image:
        """Load image from request"""
        if request.image:
            # Base64
            image_data = base64.b64decode(request.image)
            return Image.open(io.BytesIO(image_data)).convert("RGB")
        elif request.image_url:
            # URL
            import urllib.request
            with urllib.request.urlopen(request.image_url) as response:
                image_data = response.read()
            return Image.open(io.BytesIO(image_data)).convert("RGB")
        else:
            raise HTTPException(status_code=400, detail="No image provided")
    
    async def _run_inference(
        self,
        model: Any,
        image: Image.Image,
        prompt: str,
        task: str,
    ) -> Any:
        """Run inference in thread pool"""
        loop = asyncio.get_event_loop()
        
        def run():
            if task == "query" and hasattr(model, 'query'):
                result = model.query(image, prompt)
                return result.answer or result.text
            elif task == "caption" and hasattr(model, 'caption'):
                result = model.caption(image)
                return result.caption or result.text
            elif task == "detect" and hasattr(model, 'detect'):
                result = model.detect(image, prompt)
                return [{"box": [b.x_min, b.y_min, b.x_max, b.y_max], "label": b.label, "confidence": b.confidence} for b in result.boxes]
            elif task == "ocr" and hasattr(model, 'ocr'):
                result = model.ocr(image)
                return result.text
            else:
                result = model(image, prompt, task=task)
                if hasattr(result, 'text'):
                    return result.text
                return str(result)
        
        return await loop.run_in_executor(None, run)
    
    def run(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        workers: int = 1,
        reload: bool = False,
    ):
        """Run the server"""
        import uvicorn
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            workers=workers,
            reload=reload,
        )


# =============================================================================
# DOCKER DEPLOYMENT
# =============================================================================

DOCKERFILE_TEMPLATE = '''
# Viseon VLM API Server
FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    git \\
    wget \\
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 8000

# Run server
CMD ["python", "-m", "viseon.vlm.server", "--host", "0.0.0.0", "--port", "8000"]
'''

REQUIREMENTS_TEMPLATE = '''
torch>=2.0.0
transformers>=4.40.0
bitsandbytes>=0.41.0
accelerate>=0.25.0
Pillow>=10.0.0
numpy>=1.24.0
fastapi>=0.100.0
uvicorn[standard]>=0.22.0
python-multipart>=0.0.6
'''

DOCKER_COMPOSE_TEMPLATE = '''
version: '3.8'

services:
  vlm-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
      - ~/.cache/viseon:/root/.cache/viseon
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - VISEON_MAX_VRAM_GB=12
    restart: unless-stopped
'''


def generate_docker_files(output_dir: str = "."):
    """Generate Docker deployment files"""
    from pathlib import Path
    
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    
    # Dockerfile
    with open(output / "Dockerfile", "w") as f:
        f.write(DOCKERFILE_TEMPLATE.strip())
    
    # requirements.txt
    with open(output / "requirements.txt", "w") as f:
        f.write(REQUIREMENTS_TEMPLATE.strip())
    
    # docker-compose.yml
    with open(output / "docker-compose.yml", "w") as f:
        f.write(DOCKER_COMPOSE_TEMPLATE.strip())
    
    logger.info(f"Generated Docker files in {output}")
    return str(output)


# =============================================================================
# CLI
# =============================================================================

def main():
    """CLI entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Viseon VLM API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port")
    parser.add_argument("--models", nargs="+", default=["moondream3"], help="Models to load")
    parser.add_argument("--max-vram", type=float, default=12.0, help="Max VRAM GB")
    parser.add_argument("--generate-docker", action="store_true", help="Generate Docker files")
    
    args = parser.parse_args()
    
    if args.generate_docker:
        generate_docker_files()
        return
    
    server = VLMServer(
        models=args.models,
        max_vram_gb=args.max_vram,
    )
    server.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
