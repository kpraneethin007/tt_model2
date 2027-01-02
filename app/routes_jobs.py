"""HTTP job submission, status, cancellation and output delivery."""
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from app.config import DATA, ROOT, MAX_ANALYSIS_SECONDS
from app.jobs import JobManager
router = APIRouter()
JOBS = JobManager(DATA, ROOT)

@router.get("/api/files/{job_id}/{name}")
def get_output(job_id: str,name: str):
    if len(job_id) not in (12,32) or not all(c in "0123456789abcdef" for c in job_id) or name not in {"summary.json","rallies.json","ball_track.csv","preview.mp4","poses.json"}:
        raise HTTPException(404,"File not found")
    path=DATA/job_id/"results"/name
    if not path.is_file(): raise HTTPException(404,"File not available")
    return FileResponse(path,filename=name)



@router.post("/api/analyze", status_code=202)
def submit(video: UploadFile=File(...), corners: str=Form(""), ball_color: str=Form("white"),
           stabilize: bool=Form(True), enable_pose: bool=Form(False), use_learned_model: bool=Form(False),
           start_s: float=Form(0.0,ge=0,allow_inf_nan=False), duration_s: float | None=Form(None,gt=0,le=MAX_ANALYSIS_SECONDS), fast_rally: bool=Form(False), pose_only: bool=Form(False), camera_view: str=Form("unknown")):
    try:
        return JOBS.submit(video, dict(corners=corners,ball_color=ball_color,stabilize=stabilize,
            enable_pose=enable_pose,use_learned_model=use_learned_model,start_s=start_s,duration_s=duration_s,fast_rally=fast_rally,pose_only=pose_only,camera_view=camera_view))
    finally:
        video.file.close()

@router.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return JOBS.status(job_id)

@router.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    return JOBS.cancel(job_id)

