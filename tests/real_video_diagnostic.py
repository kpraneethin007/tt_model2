"""Opt-in real-video diagnostic, not an accuracy or technique-correction benchmark.

Input: a separately downloaded, permitted public table-tennis video.
The workflow uses Table tennis.webm by Evworo, CC BY-SA 3.0:
https://commons.wikimedia.org/wiki/File:Table_tennis.webm
https://creativecommons.org/licenses/by-sa/3.0/
Temporary crops are used locally for inference, never committed or exported.
"""
import json
import sys
import tempfile
from pathlib import Path

import cv2
from fastapi import UploadFile
from app import analysis_service as service
from ttanalytics.video import probe


def crop_clip(source, dest, region):
    cap=cv2.VideoCapture(str(source))
    fps=probe(source).fps
    if not cap.isOpened() or not fps:
        raise RuntimeError("Unable to decode public fixture")
    w,h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    left,right=region
    a,b=int(w*left),int(w*right)
    width=min(640,b-a)
    height=max(2,int(h*width/(b-a))//2*2)
    width=width//2*2
    writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
    try:
        if not writer.isOpened(): raise RuntimeError("Cannot create temporary test clip")
        for i in range(round(fps*3)):
            ok,frame=cap.read()
            if not ok: break
            writer.write(cv2.resize(frame[:,a:b],(width,height)))
    finally:
        cap.release()
        writer.release()


def main():
    source=Path(sys.argv[1])
    print("Public fixture: Evworo, Table tennis.webm, CC BY-SA 3.0; temporary crops for testing only.")
    print("Source:",probe(source))
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        service.DATA=root
        best=0
        for i,region in enumerate(((0.,.6),(.4,1.),(0.,1.))):
            clip=root/f"clip{i}.mp4"
            crop_clip(source,clip,region)
            with clip.open("rb") as file:
                result=service.analyze_video(
                    UploadFile(file=file,filename=clip.name),
                    corners="",ball_color="white",stabilize=False,enable_pose=True,
                    use_learned_model=False,start_s=0.,duration_s=3.,pose_only=True,
                    job_id=f"diagnostic{i}")
            count=result["coaching"]["players"]["near"]["samples"]
            print(json.dumps({"region":region,"pose_status":result["pose_status"],"frames":result["diagnostics"]["frames"],
                "raw_pose_samples":len(result["poses"]),"retained":count,"ball_samples":result["diagnostics"]["ball_samples"],"preview":bool(result["outputs"]["preview"])}))
            assert result["pose_only"] and not result["trajectory"] and not result["rallies"]
            assert result["calibration"]["mode"]=="solo_uncalibrated"
            assert result["outputs"]["preview"]
            best=max(best,count)
            if best>=5: break
        if best<5:
            raise SystemExit("Diagnostic did not retain enough confident real-video poses; inspect footage and model logs.")
        print("REAL_VIDEO_SMOKE_PASS retained_samples="+str(best))
if __name__=="__main__":
    main()
