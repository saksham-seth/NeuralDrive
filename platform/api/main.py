from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
from api.config import settings
from api.routers import videos, jobs, events, analytics


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(settings.uploads_dir, exist_ok=True)
    yield


app = FastAPI(
    title    = settings.api_title,
    version  = settings.api_version,
    docs_url = "/docs",
    lifespan = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(videos.router)
app.include_router(jobs.router)
app.include_router(events.router)
app.include_router(analytics.router)


@app.get("/health")
async def health():
    return {"status": "ok", "version": settings.api_version}