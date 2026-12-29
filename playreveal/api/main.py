"""FastAPI application entry point.

Responsibilities: router registration, CORS, lifespan, and static media serving.
No business logic here.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from playreveal.api.routers import (
    analysis,
    bench_court,
    calibration,
    calibration_profiles,
    games,
    matches,
    teams,
)
from playreveal.api.transitions import reconcile_interrupted
from playreveal.config import get_config
from playreveal.db.session import SessionLocal, init_db
from playreveal.pipeline.weights import missing_weights

logger = logging.getLogger(__name__)

_ALLOWED_ORIGINS = [
    "http://localhost:5173",  # Vite dev server (default)
    "http://localhost:5174",  # Vite dev server (fallback port)
    "http://localhost:4173",  # Vite preview
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5174",
    "http://127.0.0.1:4173",
]


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    init_db()
    with SessionLocal() as session:  # work that died with the previous process
        reconcile_interrupted(session)
    cfg = get_config()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for path, how in missing_weights(cfg).items():  # what is already analysed can still be seen
        logger.warning("Weights not found: %s. An analysis needs them; to get them: %s", path, how)
    yield


app = FastAPI(
    title="PlayReveal API",
    version="0.1.0",
    description="Basketball analysis from the video of a match.",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(games.router)
app.include_router(calibration.router)
app.include_router(calibration_profiles.router)
app.include_router(teams.router)
app.include_router(matches.router)
app.include_router(analysis.router)
app.include_router(bench_court.router)

# Serve processed media (clips, thumbnails) at /media/<game_id>/
_outputs_dir = Path("outputs")
_outputs_dir.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(_outputs_dir)), name="media")
