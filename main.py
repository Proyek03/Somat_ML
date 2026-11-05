import sys
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from config import config
from pkg.pipeline import TomatoDiseasePipeline
from routes import init_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SomaT_ML")

# Global pipeline instance
pipeline_instance = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline_instance
    logger.info("Initializing TomatoDiseasePipeline from package_dir: %s", config.PACKAGE_DIR)
    try:
        pipeline_instance = TomatoDiseasePipeline(
            package_dir=config.PACKAGE_DIR,
            device=config.DEVICE,
            verify_assets=config.VERIFY_ASSETS
        )
        logger.info("Pipeline loaded successfully on device: %s", pipeline_instance.device)
        
        # Inisialisasi routes dengan dependency injection pipeline
        app.include_router(init_router(pipeline_instance))
    except Exception as e:
        logger.error("Failed to load pipeline: %s", str(e))
        raise e

    yield
    logger.info("Shutting down SomaT_ML service...")

app = FastAPI(
    title="SomaT_ML API",
    description="Microservice Inferensi Selektif Daun Tomat (YOLOv8n + ResNet9 + DeepKNN + IACE)",
    version="13.9",
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        reload=False
    )
