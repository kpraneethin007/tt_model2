"""Application entry point. Business logic lives in independently testable modules."""
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.config import ROOT, STATIC, VERSION
from app.routes_jobs import router as jobs_router
from app.routes_calibration import router as calibration_router

from app.routes_live import router as live_router

app = FastAPI(title="RallySense", version=VERSION)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.include_router(jobs_router)
app.include_router(live_router)
app.include_router(calibration_router)
from app.routes_simlab import router as simlab_router
app.include_router(simlab_router)

@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")

@app.get("/api/health")
def health():
    return {"status":"ok","service":"RallySense","version":VERSION,
            "analysis_engine":"ttanalytics-vendored","pose_optional":True,
            "learned_ball_model_available":(ROOT/"models"/"ball_indore.pt").exists()}

from app.routes_coach import router as coach_router
app.include_router(coach_router)
