"""Frame extraction endpoint for browsers unable to decode local video."""
import tempfile
from pathlib import Path
import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from app.config import MAX_UPLOAD_BYTES, UPLOAD_ERROR
router = APIRouter()

@router.post("/api/calibration/frame")
def calibration_frame(video: UploadFile=File(...), start_s: float=Form(0.0)):
    from fastapi.responses import Response
    suffix=Path(video.filename or "clip.mp4").suffix.lower()
    if suffix not in {".mp4",".mov",".avi",".mkv",".m4v",".webm"}:
        raise HTTPException(400,"Unsupported video format")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/("clip"+suffix)
            with path.open("wb") as f:
                size=0
                while chunk:=video.file.read(1024*1024):
                    size+=len(chunk)
                    if size>MAX_UPLOAD_BYTES: raise HTTPException(413,UPLOAD_ERROR)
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
