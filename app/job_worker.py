import json, sys, traceback
from pathlib import Path
from fastapi import UploadFile, HTTPException
from app.analysis_service import analyze_video
from app.jobs import atomic

for line in sys.stdin:
    folder=Path(line.strip())
    jid=folder.name
    state=folder/"state.json"
    def progress(stage,pct):
        atomic(state,{"status":"processing","job_id":jid,"stage":stage,"progress":pct})
    try:
        req=json.loads((folder/"request.json").read_text())
        progress("Loading models and calibration",5)
        with (folder/"upload.bin").open("rb") as f:
            result=analyze_video(UploadFile(file=f,filename=req["filename"]),job_id=jid,progress=progress,**req["options"])
        atomic(state,{"status":"completed","job_id":jid,"progress":100,"result":result})
    except Exception as exc:
        traceback.print_exc()
        atomic(state,{"status":"failed","job_id":jid,"detail":str(exc.detail) if isinstance(exc,HTTPException) else str(exc)})
