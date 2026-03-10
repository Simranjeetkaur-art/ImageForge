"""
ImageForge - Production Image Comparison & Face Recognition API
FastAPI application entry point.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import structlog

from src.api.v1.router import api_router
from src.api.middleware.request_id import RequestIDMiddleware
from src.infrastructure.model_registry import ModelRegistry
from src.infrastructure.faiss_store import get_faiss_engine
from src.infrastructure.storage import get_storage
from src.infrastructure.database import init_db
from src.utils.monitoring import configure_logging, metrics_endpoint

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle handler."""
    configure_logging()
    logger.info("ImageForge starting up...")

    # Initialize database tables
    await init_db()
    logger.info("Database initialized")

    # Ensure storage bucket exists
    storage = get_storage()
    storage.ensure_bucket_exists()
    logger.info("Storage ready")

    # Load all ML models (ONCE - never per-request)
    registry = ModelRegistry.get_instance()
    registry.load_all()
    logger.info("ML models loaded")

    # Load FAISS indexes from disk
    faiss = get_faiss_engine()
    faiss.load_all()
    logger.info("FAISS indexes loaded")

    yield

    logger.info("ImageForge shutting down")


app = FastAPI(
    title="ImageForge",
    description="Production-grade image comparison and face recognition API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# Middleware (order matters - outermost first)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestIDMiddleware)

# Routes
app.include_router(api_router)

# Prometheus metrics endpoint
app.add_route("/metrics", metrics_endpoint)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception", error=str(exc), path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )
