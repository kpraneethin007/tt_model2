"""Worker-only orchestration: validate input, calibrate, track, render, report."""
import os
import json, shutil, uuid, subprocess, logging, threading
from pathlib import Path
from fastapi import File, Form, HTTPException, UploadFile
from app.config import ROOT, DATA, MAX_ANALYSIS_SECONDS
from ttanalytics.analyze import AnalysisOptions, analyze, write_outputs
from ttanalytics.video import probe
from app.table_detection import detect_video
from app.pose_metrics import summarize_poses
from app.coaching import coaching_report
from app.match_segments import analyze_segments

ANALYSIS_LOCK = threading.Lock()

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
    pose_only: bool = False,
    camera_view: str = "unknown",
    job_id: str | None = None,
    progress=None,
):
    suffix = Path(video.filename or "match.mp4").suffix.lower()
    if suffix not in {".mp4",".mov",".avi",".mkv",".m4v",".webm"}:
        raise HTTPException(400,"Unsupported video type. Upload MP4, MOV, AVI or MKV.")
    if ball_color not in {"any","white","orange"}:
        raise HTTPException(400,"ball_color must be any, white or orange.")
    job_id = job_id or uuid.uuid4().hex[:12]
    job_dir = DATA / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source = job_dir / f"input{suffix}"
    try:
        # The worker already has a private, disk-backed copy in this job.
        if getattr(video.file, "name", None) == str(job_dir / "upload.bin"):
            os.link(job_dir / "upload.bin", source)
        else:
            with source.open("wb") as f:
                shutil.copyfileobj(video.file, f)
        if source.stat().st_size == 0:
            raise HTTPException(400,"Uploaded video is empty.")
        info = probe(source)
        if start_s >= info.duration_s:
            raise HTTPException(422, "Start time must be before the end of the video.")
        logging.info("job=%s stage=calibration", job_id)
        model_path = ROOT / "models" / "ball_indore.pt"
        if use_learned_model and not pose_only and not model_path.exists():
            raise HTTPException(400,"The learned ball weights are not included in this repository. Add models/ball_indore.pt from your private tt-analytics repository or use classical mode.")
        calibration_mode = 'manual' if corners.strip() else 'automatic'
        if pose_only and not corners.strip():
            calibration_mode = 'solo_uncalibrated'
            corners = ''
            stabilize = False
        elif not corners.strip():
            corners = detect_video(source, start_s)
            if corners is None:
                raise HTTPException(422, 'Automatic table detection failed. Choose a frame with the full blue, green or grey table visible, or tap the four corners in manual calibration.')
        opts = AnalysisOptions(
            corners=corners, ball_color=ball_color, stabilize=stabilize,
            start_s=max(0.0,start_s), max_s=min(MAX_ANALYSIS_SECONDS, duration_s or MAX_ANALYSIS_SECONDS, info.duration_s-start_s), pose=enable_pose or pose_only, fast_rally=fast_rally, pose_only=pose_only,
            ball_model=str(model_path) if use_learned_model and not pose_only else None,
        )
        opts.progress = progress
        opts.preview_video = True
        opts.pose_fps = 10.0  # Wrist velocity needs consecutive samples within 180 ms.
        if not ANALYSIS_LOCK.acquire(blocking=False):
            raise HTTPException(429, "Another analysis is running. Please retry after it completes.")
        try:
            logging.info("job=%s stage=tracking", job_id)
            result = analyze_segments(source, opts, info)
            out_dir = job_dir / "results"
            if progress: progress("Rendering annotated video", 85)
            logging.info("job=%s stage=render", job_id)
            summary = write_outputs(result, opts, out_dir)
            if progress: progress("Encoding video", 95)
            preview = out_dir / "preview.mp4"
            if preview.exists():
                converted = out_dir / "browser.mp4"
                try:
                    subprocess.run(["ffmpeg","-y","-i",str(preview),"-c:v","libx264","-threads","1","-preset","ultrafast","-pix_fmt","yuv420p","-movflags","+faststart",str(converted)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=max(180, opts.max_s*2))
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
            "job_id":job_id,"pose_only":pose_only,"diagnostics":{"frames":result.frames_processed,"ball_samples":len(result.ball),"warnings":(["No ball trajectory detected. Check calibration and ball visibility."] if not result.ball and not pose_only else []) + (["No rallies detected. Tracking may be incomplete."] if not result.rallies and not pose_only else [])},"calibration":{"mode":calibration_mode,"corners":corners},"summary":summary,"rallies":[r.to_dict() for r in result.rallies],
            "preview_start":round(opts.start_s*(info.fps or 30))/(info.fps or 30),
            "trajectory":trajectory,"image_plane_speed":speed,
            "poses":[p.to_dict() for p in result.poses],
            "pose_status":result.pose_status,
            "pose_metrics":summarize_poses(result.poses),
            "coaching":{**coaching_report(result.poses), "selection_mode":calibration_mode},
            "outputs":{"summary":f"/api/files/{job_id}/summary.json",
                       "rallies":f"/api/files/{job_id}/rallies.json",
                       "ball_track":f"/api/files/{job_id}/ball_track.csv",
                       "preview":f"/api/files/{job_id}/preview.mp4" if (out_dir/"preview.mp4").exists() else None,
                       "poses":f"/api/files/{job_id}/poses.json" if (out_dir/"poses.json").exists() else None},
            "limitations":{"speed":"Image-plane px/s only; not calibrated physical ball speed.",
                           "trajectory":"2D image trajectory; single-camera footage does not provide true 3D flight.",
                           "physics":"Bounce/hit events use image-velocity and table-plane geometry heuristics, not a validated 3D aerodynamic physics solver."}
        }
        if pose_only or enable_pose:
            from app.intelligence import analyze_motion
            if progress:
                progress("Reviewing shot evidence",98)
            try:
                payload["intelligence"]=analyze_motion(source,result,opts,trajectory,camera_view)
            except Exception:
                logging.exception("Optional shot analysis failed")
                payload["diagnostics"]["warnings"].append("Shot analysis unavailable. Pose review remains available.")
        if calibration_mode == "solo_uncalibrated":
            payload["diagnostics"]["warnings"].append("Solo practice: fixed camera, one visible player only; ambiguous frames omitted. No table calibration or persistent identity.")
        task = os.getenv("RALLYSENSE_WORLD_TASK")
        if corners and result.poses and opts.max_s <= 60:
            try:
                from app.court import game_report
                payload["court"] = game_report(source, result, opts, task)
            except Exception:
                logging.exception("Optional two-player comparison failed")
                payload["diagnostics"]["warnings"].append("Court replay unavailable for this clip.")
        if task and calibration_mode == "solo_uncalibrated" and opts.max_s<=60:
            try:
                from app.pose3d import export
                world = export(source, task, out_dir/"world.json", max_seconds=opts.max_s,
                               start_seconds=opts.start_s)
                if world["frames"]:
                    payload["world"] = world
                else:
                    payload["diagnostics"]["warnings"].append("No unambiguous 3D samples.")
            except Exception:
                logging.exception("Optional 3D export failed")
                payload["diagnostics"]["warnings"].append("3D estimates unavailable. Use the 2D replay.")
        with (job_dir/"result.json").open("w") as report:
            json.dump(payload,report,separators=(",",":"))
        logging.info("job=%s stage=completed frames=%s ball=%s poses=%s", job_id, result.frames_processed, len(result.ball), len(result.poses))
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500,f"Analysis failed: {type(exc).__name__}: {exc}") from exc
    finally:
        video.file.close()

