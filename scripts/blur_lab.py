"""Single-owner experiment server. Run separately from the production application."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import math
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time

import cv2
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .blur_track import scan
from .blur_infer import hybrid, render

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
ROOT = Path(__file__).resolve().parents[1]
V5 = '892079ebcd2d1a5102a2e084cf713c9da35e02df62369e7c3576da95f2b48cd1'
LIMIT = 200 * 1024**2
pool = ThreadPoolExecutor(max_workers=1)
lock = threading.Lock()
jobs = {}


def configure(private):
    global work, weights, sample, baseline
    weights = private/'pilot5/weights.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != V5:
        raise RuntimeError('Expected the v5 pilot weights')
    sample = private/'lab/sample.mp4'
    baseline = private/'baseline.pt'
    work = private/'lab/runs'
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)


def sweep():
    while True:
        with lock:
            for p in work.iterdir():
                if (p.is_dir() and not p.is_symlink() and len(p.name)==32
                        and not jobs.get(p.name, {}).get('busy')
                        and time.time()-p.stat().st_mtime > 86400):
                    jobs.pop(p.name, None)
                    shutil.rmtree(p, ignore_errors=True)
        time.sleep(600)


@app.middleware('http')
async def private_headers(request, call_next):
    if request.method != 'GET' and request.headers.get('x-rally-lab') != '1':
        return Response(status_code=403)
    response = await call_next(request)
    response.headers['Cache-Control'] = 'private, no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    return response


@app.get('/')
def home():
    return FileResponse(Path(__file__).with_name('blur_lab.html'))


@app.post('/clips')
def create(demo: bool = False):
    with lock:
        if len(jobs)>=50 or shutil.disk_usage(work).free < 2*1024**3:
            raise HTTPException(409, 'Storage limit reached. Clear an earlier test.')
        token = secrets.token_hex(16)
        path = work/token
        path.mkdir(mode=0o700)
        jobs[token] = dict(stage='Uploading', demo=demo, busy=False)
        if demo:
            shutil.copyfile(sample,path/'input.mp4')
        return dict(id=token)


def lookup(token):
    if token not in jobs:
        raise HTTPException(404, 'Test expired. Choose your video again.')
    return jobs[token]


@app.post('/clips/{token}/chunk')
async def chunk(token: str, offset: int, request: Request):
    size = int(request.headers.get('content-length', 0))
    if not 0<size<=4*1024**2 or offset+size>LIMIT:
        raise HTTPException(413, 'Use a video under 200 MB.')
    data = await request.body()
    with lock:
        job = lookup(token)
        f = work/token/'input.mp4'
        if job['demo'] or job['stage']!='Uploading' or offset!=(f.stat().st_size if f.exists() else 0):
            raise HTTPException(409, 'Upload interrupted. Select the file again.')
        with f.open('ab') as out:
            out.write(data)
    return dict(received=len(data))


@app.post('/clips/{token}/inspect')
def inspect(token: str):
    job = lookup(token)
    if job['stage']!='Uploading':
        raise HTTPException(409, 'Already inspected.')
    video = str(work/token/'input.mp4')
    try:
        info = subprocess.check_output([
            'ffprobe','-v','error','-protocol_whitelist','file','-format_whitelist',
            'mov,matroska,webm','-select_streams','V:0','-show_entries',
            'stream=width,height','-of','json',video], timeout=20)
        stream = json.loads(info)['streams'][0]
        if stream['width']*stream['height']>4096*2160:
            raise ValueError
        cap = cv2.VideoCapture(video)
        try:
            fps, count = cap.get(5), int(cap.get(7))
            ok, frame = cap.read()
            if not ok or not 5<=fps<=120 or count<6 or count/fps>300:
                raise ValueError
            h,w = frame.shape[:2]
        finally:
            cap.release()
    except (ValueError, KeyError, IndexError, subprocess.SubprocessError, cv2.error):
        raise HTTPException(422, 'Try a short MP4 or MOV up to 5 minutes and 4K.')
    job.update(stage='Ready',width=w,height=h,fps=fps,count=count,comparison=baseline.exists())
    return job


@app.get('/clips/{token}/still')
def still(token: str, start: int = 0):
    job = lookup(token)
    if not 0<=start<job.get('count',0):
        raise HTTPException(422,'Invalid frame.')
    cap = cv2.VideoCapture(str(work/token/'input.mp4'))
    try:
        if start:
            cap.set(1,start)
        ok, frame = cap.read()
        if not ok:
            raise HTTPException(422,'Cannot preview this frame.')
        return Response(cv2.imencode('.jpg',frame)[1].tobytes(),media_type='image/jpeg')
    finally:
        cap.release()


class Settings(BaseModel):
    roi: tuple[int,int,int,int]
    start: int = Field(ge=0)
    frames: int = Field(ge=6,le=300)
    diameter: int = Field(ge=2,le=80)
    compare: bool = False


def general(video, rows, roi, start):
    from ttanalytics.learned import LearnedBallDetector
    from .blur_track import skip_frames
    detector = LearnedBallDetector(str(baseline))
    x,y,w,h = roi
    cap = cv2.VideoCapture(video)
    result = []
    try:
        skip_frames(cap,start)
        for i in range(start,rows[-1]['frame']+1):
            ok, f = cap.read()
            if not ok:
                raise ValueError('Missing frame')
            peaks = detector.candidates(i,i/cap.get(5),f)
            if i < rows[0]['frame']:
                continue
            best = max((q for q in peaks if x<=q.x<x+w and y<=q.y<y+h),
                       key=lambda q:q.score,default=None)
            p = None
            if best:
                xy = [best.x,best.y]
                p = dict(center=xy,endpoints=[xy,xy],interpolated=False)
            result.append(dict(frame=i,court='General',point=p))
    finally:
        cap.release()
    return result


def encode(folder, video, track, name):
    render(video,track,folder/'temp.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(folder/'temp.mp4'),
                    '-vf','scale=min(1280\\,iw):-2','-an','-threads','2','-c:v','libx264',
                    '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',
                    str(folder/(name+'.mp4'))],check=True,timeout=300)
    (folder/'temp.mp4').unlink()
    (folder/(name+'.json')).write_text(json.dumps(track))
    measured = sum(bool(r['point']) and not r['point']['interpolated'] for r in track)
    inferred = sum(bool(r['point']) and r['point']['interpolated'] for r in track)
    return dict(measured=measured,inferred=inferred,total=len(track))


def process(token, settings):
    job = jobs[token]
    folder = work/token
    video = str(folder/'input.mp4')
    x,y,w,h = settings.roi
    anchors = [[x+w*.08,y+h*.55],[x+w*.92,y+h*.55]]
    try:
        job['stage']='Finding motion in the selected court'
        rows = scan(video,settings.roi,anchors,settings.diameter,'BlurBall v5',
                    settings.frames,settings.start)
        if not rows:
            raise ValueError('No frames')
        job['stage']='Scoring candidates with BlurBall v5'
        track,_ = hybrid(video,rows,weights,settings.diameter)
        job['stage']='Rendering the tracked rally'
        job['blur'] = encode(folder,video,track,'blur')
        if settings.compare:
            job['stage']='Running General BallNet'
            other = general(video,rows,settings.roi,settings.start)
            job['general'] = encode(folder,video,other,'general')
        job['stage']='Complete'
    except Exception:
        logging.exception('Preview processing failed')
        job['stage']='Failed'
    finally:
        job['busy']=False


@app.post('/clips/{token}/run')
def run(token: str, settings: Settings):
    with lock:
        job = lookup(token)
        if job['busy'] or 'width' not in job:
            raise HTTPException(409,'This clip is not ready.')
        x,y,w,h = settings.roi
        if (min(x,y)<0 or min(w,h)<48 or x+w>job['width'] or y+h>job['height']
                or settings.start+settings.frames>job['count']
                or settings.frames>math.ceil(10*job['fps'])):
            raise HTTPException(422,'Choose a larger court or a shorter interval.')
        if settings.compare and not baseline.exists():
            raise HTTPException(422,'General weights unavailable.')
        for key in ['blur','general']:
            job.pop(key,None)
        job.update(busy=True,stage='Queued')
        pool.submit(process,token,settings)
    return dict(queued=True)


@app.get('/clips/{token}')
def status(token: str):
    return lookup(token).copy()


@app.get('/clips/{token}/{name}')
def output(token: str, name: str):
    job = lookup(token)
    if name not in ('blur.mp4','blur.json','general.mp4','general.json') or name.split('.')[0] not in job:
        raise HTTPException(404)
    return FileResponse(work/token/name)


@app.delete('/clips/{token}')
def delete(token: str):
    with lock:
        if lookup(token)['busy']:
            raise HTTPException(409,'Wait for processing to finish.')
        shutil.rmtree(work/token)
        del jobs[token]
    return dict(removed=True)


if __name__=='__main__':
    import uvicorn
    parser=argparse.ArgumentParser()
    parser.add_argument('private',type=Path)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=3001)
    args=parser.parse_args()
    sys.path.insert(0,str(ROOT/'vendor/ttanalytics/src'))
    configure(args.private.resolve())
    threading.Thread(target=sweep,daemon=True).start()
    uvicorn.run(app,host=args.host,port=args.port,access_log=False)
