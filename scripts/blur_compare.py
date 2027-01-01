"""Pair experimental measurements with an explicitly supplied RallySense baseline."""
import argparse
import json
from pathlib import Path
import time

import cv2
import torch
from ttanalytics.learned import LearnedBallDetector
from .blur_infer import metrics
from .blur_track import skip_frames


def compare(job, predictions, baseline, report):
    labels=json.loads(Path(job['checkpoint']).read_text())
    targets={r['frame']:r for r in labels['annotations']
             if r['clip']==job['clip'] and r.get('court')==job['court']}
    start=job.get('start',0)
    predicted=[r for r in predictions if start+2<=r['frame']<start+job['count']-1]
    if not predicted or not targets:
        raise ValueError('No common court data')
    detector=LearnedBallDetector(str(baseline))
    cap=cv2.VideoCapture(job['video'])
    x,y,w,h=job['roi']
    rows=[]
    fps=cap.get(5)
    before=time.perf_counter()
    try:
        skip_frames(cap,start)
        for i in range(start,predicted[-1]['frame']+1):
            ok,frame=cap.read()
            if not ok:
                raise ValueError('Incomplete input')
            points=detector.candidates(i,i/fps,frame)
            if i<start+2:
                continue
            p=next((q for q in points if x<=q.x<x+w and y<=q.y<y+h),None)
            rows.append(dict(frame=i,point=dict(center=[p.x,p.y],interpolated=False) if p else None))
    finally:
        cap.release()
    if [r['frame'] for r in rows]!=[r['frame'] for r in predicted]:
        raise ValueError('Different evaluation intervals')
    results=dict(baseline=metrics(rows,targets),hybrid=metrics(predicted,targets),
                 baseline_seconds=time.perf_counter()-before, fps=fps)
    report.write_text(json.dumps(results,indent=2))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('job','track','baseline','report'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    print(compare(json.loads(args.job.read_text()),json.loads(args.track.read_text()),
                  args.baseline,args.report))
