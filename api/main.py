"""
FastAPI Application — Main API server with static dashboard serving.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from utils.logger import system_logger

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, cleanup on shutdown."""
    system_logger.info("API server starting — loading models...")
    try:
        from ensemble.ensemble_engine import EnsembleEngine
        engine = EnsembleEngine()
        engine.load_models()
        app.state.ensemble_engine = engine
        system_logger.info("Models loaded successfully")
    except Exception as exc:
        system_logger.warning("Could not load models on startup: %s", exc)
        app.state.ensemble_engine = None
    yield
    system_logger.info("API server shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="NSE Stock Predictor API",
        description=(
            "Professional-grade short-term stock movement prediction "
            "for Indian market (NSE). Ensemble ML models with risk management."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Serve static files (CSS, JS)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # Register API routes
    from api.routes import router
    app.include_router(router)

    # Serve dashboard at root
    @app.get("/", include_in_schema=False)
    async def serve_dashboard():
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
