from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
import subprocess
import logging
import threading
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "ttanalytics" / "src"
import sys
sys.path.insert(0, str(VENDOR))

from ttanalytics.analyze import AnalysisOptions, analyze, write_outputs
from ttanalytics.video import probe
from app.table_detection import detect_video

app = FastAPI(title="RallySense", version="0.4.6")
STATIC = ROOT / "app" / "static"
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
ANALYSIS_LOCK = threading.Lock()
app.mount("/static", StaticFiles(directory=STATIC), name="static")

@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")

@app.get("/api/health")
def health():
    return {"status":"ok","service":"RallySense","analysis_engine":"ttanalytics-vendored",
            "pose_optional":True,"learned_ball_model_available":(ROOT/"models"/"ball_indore.pt").exists()}

def analyze_video(
    video: UploadFile = File(...),
    corners: str = Form(""),
    ball_color: str = Form("white"),
    stabilize: bool = Form(True),
    enable_pose: bool = Form(False),
    use_learned_model: bool = Form(False),
    start_s: float = Form(0.0),
    duration_s: float | None = Form(None),
    fast_rally: bool = False,
    job_id: str | None = None,
    progress=None,
):
    suffix = Path(video.filename or "match.mp4").suffix.lower()
    if suffix not in {".mp4",".mov",".avi",".mkv",".m4v"}:
        raise HTTPException(400,"Unsupported video type. Upload MP4, MOV, AVI or MKV.")
    if ball_color not in {"any","white","orange"}:
        raise HTTPException(400,"ball_color must be any, white or orange.")
    job_id = job_id or uuid.uuid4().hex[:12]
    job_dir = DATA / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source = job_dir / f"input{suffix}"
    try:
        with source.open("wb") as f:
            shutil.copyfileobj(video.file, f)
        if source.stat().st_size == 0:
            raise HTTPException(400,"Uploaded video is empty.")
        info = probe(source)
        model_path = ROOT / "models" / "ball_indore.pt"
        if use_learned_model and not model_path.exists():
            raise HTTPException(400,"The learned ball weights are not included in this repository. Add models/ball_indore.pt from your private tt-analytics repository or use classical mode.")
        calibration_mode = 'manual' if corners.strip() else 'automatic'
        if not corners.strip():
            corners = detect_video(source, start_s)
            if corners is None:
                raise HTTPException(422, 'Automatic table detection failed. Choose a frame with the full blue or green table visible, or tap the four corners in manual calibration.')
        opts = AnalysisOptions(
            corners=corners, ball_color=ball_color, stabilize=stabilize,
            start_s=max(0.0,start_s), max_s=min(120.0, max(0.1, duration_s or 10.0)), pose=enable_pose, fast_rally=fast_rally,
            ball_model=str(model_path) if use_learned_model else None,
        )
        opts.progress = progress
        opts.preview_video = True
        opts.pose_fps = 3.0
        if not ANALYSIS_LOCK.acquire(blocking=False):
            raise HTTPException(429, "Another analysis is running. Please retry after it completes.")
        try:
            result = analyze(source, opts)
            out_dir = job_dir / "results"
            if progress: progress("Rendering annotated video", 85)
            summary = write_outputs(result, opts, out_dir)
            if progress: progress("Encoding video", 95)
            preview = out_dir / "preview.mp4"
            if preview.exists():
                converted = out_dir / "browser.mp4"
                try:
                    subprocess.run(["ffmpeg","-y","-i",str(preview),"-c:v","libx264","-threads","1","-preset","ultrafast","-pix_fmt","yuv420p","-movflags","+faststart",str(converted)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=180)
                    converted.replace(preview)
                except (OSError, subprocess.SubprocessError):
                    logging.warning("Browser preview conversion failed")
        finally:
            ANALYSIS_LOCK.release()
        # Provide a light JSON trajectory payload for the browser; original files stay on server.
        trajectory = [{"frame":o.frame,"t":round(o.t,4),"x":round(o.x,2),"y":round(o.y,2),
                       "score":round(o.score,3),"interpolated":o.interpolated} for o in result.ball]
        speed = []
        for a,b in zip(result.ball,result.ball[1:]):
            dt=b.t-a.t
            if dt>0 and b.frame-a.frame<=3 and not (a.interpolated or b.interpolated):
                speed.append({"t":b.t,"image_speed_px_s":round(((b.x-a.x)**2+(b.y-a.y)**2)**0.5/dt,1)})
        payload = {
            "job_id":job_id,"diagnostics":{"frames":result.frames_processed,"ball_samples":len(result.ball),"warnings":(["No ball trajectory detected. Check calibration and ball visibility."] if not result.ball else []) + (["No rallies detected. Tracking may be incomplete."] if not result.rallies else [])},"calibration":{"mode":calibration_mode,"corners":corners},"summary":summary,"rallies":[r.to_dict() for r in result.rallies],
            "trajectory":trajectory,"image_plane_speed":speed,
            "poses":[p.to_dict() for p in result.poses],
            "pose_status":result.pose_status,
            "outputs":{"summary":f"/api/files/{job_id}/summary.json",
                       "rallies":f"/api/files/{job_id}/rallies.json",
                       "ball_track":f"/api/files/{job_id}/ball_track.csv",
                       "preview":f"/api/files/{job_id}/preview.mp4" if (out_dir/"preview.mp4").exists() else None,
                       "poses":f"/api/files/{job_id}/poses.json" if (out_dir/"poses.json").exists() else None},
            "limitations":{"speed":"Image-plane px/s only; not calibrated physical ball speed.",
                           "trajectory":"2D image trajectory; single-camera footage does not provide true 3D flight.",
                           "physics":"Bounce/hit events use image-velocity and table-plane geometry heuristics, not a validated 3D aerodynamic physics solver."}
        }
        (job_dir/"result.json").write_text(json.dumps(payload,indent=2))
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500,f"Analysis failed: {type(exc).__name__}: {exc}") from exc
    finally:
        video.file.close()

@app.get("/api/files/{job_id}/{name}")
def get_output(job_id: str,name: str):
    if not all(c in "0123456789abcdef" for c in job_id) or name not in {"summary.json","rallies.json","ball_track.csv","preview.mp4","poses.json"}:
        raise HTTPException(404,"File not found")
    path=DATA/job_id/"results"/name
    if not path.is_file(): raise HTTPException(404,"File not available")
    return FileResponse(path,filename=name)

from app.jobs import JobManager
JOBS = JobManager(DATA, ROOT)

@app.post("/api/analyze", status_code=202)
def submit(video: UploadFile=File(...), corners: str=Form(""), ball_color: str=Form("white"),
           stabilize: bool=Form(True), enable_pose: bool=Form(False), use_learned_model: bool=Form(False),
           start_s: float=Form(0.0), duration_s: float | None=Form(None), fast_rally: bool=Form(False)):
    try:
        return JOBS.submit(video, dict(corners=corners,ball_color=ball_color,stabilize=stabilize,
            enable_pose=enable_pose,use_learned_model=use_learned_model,start_s=start_s,duration_s=duration_s,fast_rally=fast_rally))
    finally:
        video.file.close()

@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return JOBS.status(job_id)

@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    return JOBS.cancel(job_id)

@app.post("/api/calibration/frame")
def calibration_frame(video: UploadFile=File(...), start_s: float=Form(0.0)):
    from fastapi.responses import Response
    suffix=Path(video.filename or "clip.mp4").suffix.lower()
    if suffix not in {".mp4",".mov",".avi",".mkv",".m4v"}:
        raise HTTPException(400,"Unsupported video format")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/("clip"+suffix)
            with path.open("wb") as f:
                size=0
                while chunk:=video.file.read(1024*1024):
                    size+=len(chunk)
                    if size>100*1024*1024: raise HTTPException(413,"Maximum upload 100 MB")
                    f.write(chunk)
            cap=cv2.VideoCapture(str(path))
            try:
                cap.set(cv2.CAP_PROP_POS_MSEC,max(0,start_s)*1000)
                ok,frame=cap.read()
                if not ok: raise HTTPException(422,"Cannot decode frame at selected time")
                ok,encoded=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,85])
                if not ok: raise HTTPException(422,"Cannot encode preview")
                return Response(encoded.tobytes(),media_type="image/jpeg",headers={"Cache-Control":"no-store"})
            finally:
                cap.release()
    finally:
        video.file.close()
