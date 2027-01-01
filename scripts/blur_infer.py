"""Optional offline hybrid tracker, isolated from the production detector."""
from collections import deque
import time
import cv2
import numpy as np
import torch
from .blur_track import geometry, link, fill, skip_frames
from .blur_model import REVISION, build


def load(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint['config']['revision']!=REVISION or checkpoint['config']['init']!='random':
        raise ValueError('Unexpected model lineage')
    model=build()
    model.load_state_dict(checkpoint['model'])
    return model.eval().to(memory_format=torch.channels_last)


def refine(frames, candidate, diameter):
    """Keep original-resolution endpoints, use neural evidence from three local crops."""
    scale=min(1.,4/diameter)
    x,y=candidate['center']
    affine=np.float32([[scale,0,32-scale*x],[0,scale,24-scale*y]])
    crop=[cv2.warpAffine(f,affine,(64,48),flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE) for f in frames]
    return np.concatenate(crop,2).transpose(2,0,1).astype(np.float32)/255


@torch.inference_mode()
def hybrid(video,rows,weights,diameter):
    model=load(weights)
    cap=cv2.VideoCapture(str(video))
    fps=cap.get(cv2.CAP_PROP_FPS)
    window=deque(maxlen=3)
    timeline=[]
    start=time.perf_counter()
    try:
        # Proposals use symmetric neighbours, but real supervision is on
        # the final frame of a causal triplet.
        first=rows[0]['frame']
        skip_frames(cap,max(0,first-2))
        for i,row in enumerate(rows):
            if row['frame']!=rows[0]['frame']+i:
                raise ValueError('Require contiguous frame records')
            for _ in range(min(first+1,3) if i==0 else 1):
                ok,f=cap.read()
                if not ok:
                    raise ValueError('Missing input frame')
                window.append(f)
            if len(window)<3:
                timeline.append(row['candidates'])
                continue
            candidates=row['candidates']
            points=[]
            if candidates:
                x=np.stack([refine(window,p,diameter) for p in candidates])
                heat=model(torch.from_numpy(x).contiguous(memory_format=torch.channels_last))[0].sigmoid()
                for p,h in zip(candidates,heat[:,-1].numpy()):
                    presence=float(h[19:30,25:40].max())
                    # Synthetic confidence shifts on real backgrounds. Use it as
                    # corroborating evidence without vetoing native measurements.
                    score=p['score']*(.85+.30*presence)
                    points.append(dict(p,presence=presence,score=score))
            timeline.append(points)
    finally:
        cap.release()
    result=fill(link(timeline,diameter,fps),diameter,fps)
    return [dict(frame=r['frame'],court=r['court'],point=p) for r,p in zip(rows,result)],time.perf_counter()-start


def render(video,rows,destination):
    cap=cv2.VideoCapture(str(video))
    writer=None
    try:
        skip_frames(cap,rows[0]['frame'])
        for row in rows:
            ok,f=cap.read()
            if not ok:
                raise ValueError('Video ended early')
            if writer is None:
                writer=cv2.VideoWriter(str(destination),cv2.VideoWriter_fourcc(*'mp4v'),
                                       cap.get(5),f.shape[:2][::-1])
                if not writer.isOpened():
                    raise RuntimeError('Cannot encode video')
            p=row['point']
            status='no observation'
            if p:
                xy=tuple(np.rint(p['center']).astype(int))
                status='interpolated' if p['interpolated'] else 'detection'
                color=(0,180,255) if p['interpolated'] else (70,255,80)
                cv2.circle(f,xy,20,color,2)
                if not p['interpolated']:
                    a,b=np.rint(p['endpoints']).astype(int)
                    cv2.line(f,tuple(a),tuple(b),color,2)
            cv2.putText(f,f"{row['court']}  {row['frame']}  {status}",(15,48),0,1,(255,255,255),2)
            writer.write(f)
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def metrics(rows, labels, tolerance=3, fast=10):
    """Score one court. Label keys are frame numbers, visibility is explicitly reviewed."""
    visible=hits=blur=blur_hits=absent=false=wrong=pairs=continuous=0
    previous=None
    errors=[]
    for row in rows:
        i=row['frame']
        label=labels.get(i)
        if not label or label['status'] not in ('visible_blur','absent'):
            previous=None
            continue
        p=row['point']
        detected=bool(p and not p['interpolated'])
        if label['status']=='absent':
            absent+=1
            false+=int(detected)
            previous=None
            continue
        visible+=1
        truth=geometry(label['endpoints'])
        long=truth['length']>=fast
        blur+=int(long)
        match=False
        if detected:
            error=float(np.linalg.norm(np.subtract(p['center'],truth['center'])))
            errors.append(error)
            match=error<=tolerance
            wrong+=int(not match)
        hits+=int(match)
        blur_hits+=int(match and long)
        if previous and previous[0]==i-1:
            pairs+=1
            continuous+=int(previous[1] and match)
        previous=(i,match)
    def ratio(n,d):
        return n/d if d else None
    return dict(visible=visible,blurred=blur,absent=absent,hits=hits,wrong=wrong,
                recall=ratio(hits,visible),fast_recall=ratio(blur_hits,blur),
                precision=ratio(hits,hits+wrong+false),background_rejection=ratio(absent-false,absent),
                false_positives_per_frame=ratio(false+wrong,visible+absent),
                median_error=float(np.median(errors)) if errors else None,
                continuity=ratio(continuous,pairs))
