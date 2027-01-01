"""Offline video experiment using a private JSON job specification."""
import argparse
import json
import time
from pathlib import Path

import cv2
import torch

from .blur_track import scan
from .blur_infer import hybrid, metrics, render


def run(job, out):
    out.mkdir(parents=True, exist_ok=True)
    video = job['video']
    cap = cv2.VideoCapture(video)
    fps = cap.get(5)
    shape = [int(cap.get(i)) for i in (3,4)]
    cap.release()
    start = time.perf_counter()
    rows = scan(video, job['roi'], job['anchors'], job['diameter'], job['court'],
                job['count'],job.get('start',0))
    elapsed = time.perf_counter()-start
    (out/'proposals.json').write_text(json.dumps(rows))
    return finish(job, out, rows, elapsed, fps, shape)


def finish(job,out,rows,elapsed,fps,shape):
    track, seconds = hybrid(job['video'],rows,job['weights'],job['diameter'])
    (out/'track.json').write_text(json.dumps(track))
    info = dict(video_fps=fps,resolution=shape,frames=len(track),
                measured=sum(bool(r['point']) and not r['point']['interpolated'] for r in track),
                inferred=sum(bool(r['point']) and r['point']['interpolated'] for r in track),
                refinement_fps=len(rows)/seconds,
                pipeline_fps=len(rows)/(elapsed+seconds) if elapsed is not None else None)
    if job.get('checkpoint'):
        checkpoint=json.loads(Path(job['checkpoint']).read_text())
        labels={a['frame']:a for a in checkpoint['annotations']
                if a['clip']==job['clip'] and a.get('court')==job['court']}
        info['metrics']=metrics([r for r in track if r['frame']>=2],labels)
    (out/'report.json').write_text(json.dumps(info,indent=2))
    render(job['video'],track,out/'annotated.mp4')
    return info


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('job',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    print(run(json.loads(args.job.read_text()),args.out))
