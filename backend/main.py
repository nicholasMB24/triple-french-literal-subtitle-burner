from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.routers.jobs import router as jobs_router
from backend.config import ROOT

app = FastAPI(title="Translation App", version="0.1.0")

app.include_router(jobs_router)

# Serve the frontend from /frontend/index.html
frontend_dir = ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(str(frontend_dir / "index.html"))
