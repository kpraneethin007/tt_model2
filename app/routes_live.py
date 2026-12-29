"""Sampled live ball inference with backpressure and a single live session."""
import asyncio, threading
import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from app.config import ROOT
from ttanalytics.learned import LearnedBallDetector
from app.table_detection import detect_frame
from ttanalytics.ball_validation import LiveEvidence
router=APIRouter()
lock=threading.Lock()

@router.websocket("/api/live")
async def live(ws: WebSocket):
    await ws.accept()
    if not lock.acquire(blocking=False):
        await ws.close(code=1013)
        return
    try:
        path=ROOT/"models"/"ball_indore.pt"
        if not path.exists():
            await ws.send_json({"error":"Learned ball model unavailable"})
            return
        det=await asyncio.to_thread(LearnedBallDetector,str(path))
        evidence=LiveEvidence()
        idx=0
        corners=None
        while True:
            data=await asyncio.wait_for(ws.receive_bytes(),timeout=30)
            if len(data)>500000:
                await ws.close(code=1009)
                return
            frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if frame is None or frame.shape[0]*frame.shape[1]>1000000:
                await ws.send_json({"error":"Invalid frame"})
                return
            idx+=1
            obs=await asyncio.to_thread(det.candidates,idx,0.,frame)
            if idx%15==1:
                corners=await asyncio.to_thread(detect_frame,frame)
            obs=evidence.update(obs,frame.shape[1])
            await ws.send_json({"frame":idx,"ball":[{"x":o.x,"y":o.y,"score":o.score} for o in obs],"corners":corners.tolist() if corners is not None else None})
    except (WebSocketDisconnect,asyncio.TimeoutError):
        pass
    finally:
        lock.release()
