"""Wrist-conditioned 2D racket localization. Never infer a face normal."""
import math
import cv2
import numpy as np
import torch
from torch import nn


class RacketNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        channels=5
        for dilation in (1,1,2,4,4,2):
            layers.extend([nn.Conv2d(channels,16,3,padding=dilation,dilation=dilation),
                           nn.BatchNorm2d(16),nn.SiLU()])
            channels=16
        self.net=nn.Sequential(*layers,nn.Conv2d(16,4,1))

    def forward(self,x):
        return self.net(x)


def patch(image,wrist,extent):
    scale=extent/64
    origin=np.asarray(wrist)-32*scale
    affine=np.float32([[scale,0,origin[0]],[0,scale,origin[1]]])
    return cv2.warpAffine(image,affine,(64,64),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)


def tensor(images):
    yy,xx=np.mgrid[-32:32,-32:32]/32
    batch=np.asarray(images,np.float32).transpose(0,3,1,2)/255
    return torch.tensor(np.concatenate([batch,np.broadcast_to([xx,yy],(len(batch),2,64,64))],1),
                        dtype=torch.float32)


def decode(heat,wrist,extent,threshold=.55):
    points=[]
    for channel in heat[:3]:
        y,x=np.unravel_index(channel.argmax(),channel.shape)
        points.append(np.array([x,y],float))
    center,tip,handle=points
    confidence=float(min(h.max() for h in heat[:3]))
    empty=dict(visibility='unknown',confidence=confidence)
    if (confidence<threshold or np.linalg.norm(handle-32)>12 or
            not 4<np.linalg.norm(center-handle)<31 or np.linalg.norm(tip-center)<2 or
            np.dot(center-handle,tip-center)<=0):
        return empty
    def native(x):
        return (np.asarray(wrist)+(x-32)*extent/64).tolist()
    contours,_=cv2.findContours((heat[3]>.5).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    outline=[]
    for c in contours:
        if cv2.pointPolygonTest(c,tuple(center),False)>=0:
            outline=[native(q[0]) for q in cv2.approxPolyDP(c,1,True)]
            break
    return dict(visibility='candidate',confidence=confidence,center=native(center),
                tip=native(tip),handle=native(handle),outline=outline)


def update(track,key,t,wrist,extent,p):
    """Associate consecutive detections in wrist-relative coordinates. Never fill gaps."""
    previous=track.pop(key,None)
    if 'center' not in p:
        return p
    center=np.array(p['center'])
    offset=center-wrist
    velocity=None
    if previous and 0<t-previous[0]<=.2:
        dt=t-previous[0]
        if np.linalg.norm(offset-previous[2])>extent*.85:
            return dict(visibility='unknown',confidence=p['confidence'])
        velocity=((center-previous[1])/dt).tolist()
    track[key]=(t,center,offset)
    dx,dy=np.subtract(p['tip'],p['handle'])
    return dict(p,axis_deg=math.degrees(math.atan2(dy,dx)),velocity_px_s=velocity,
                wrist_offset_px=offset.tolist())


@torch.inference_mode()
def track_rackets(model,source,poses):
    from ttanalytics.video import iter_frames
    if not poses:
        return {}
    targets={}
    for p in poses:
        targets.setdefault(p.frame,[]).append(p)
    out,history={},{}
    end=max(targets)
    for idx,_,frame in iter_frames(source,0,None):
        if idx>end:
            break
        batch=[]
        for p in targets.get(idx,[]):
            for arm,w,s,h in [('left',9,5,11),('right',10,6,12)]:
                if not np.all(p.scores[[w,s,h]]>=.5) or not np.isfinite(p.keypoints[[w,s,h]]).all():
                    continue
                extent=np.linalg.norm(p.keypoints[s]-p.keypoints[h])*1.25
                if extent>=40:
                    batch.append((p,arm,p.keypoints[w],float(extent)))
        if batch:
            maps=model(tensor([patch(frame,w,e) for _,_,w,e in batch])).sigmoid().numpy()
            for (p,arm,w,e),heat in zip(batch,maps):
                out[p.player,p.frame,arm]=update(history,(p.player,arm),p.t,w,e,decode(heat,w,e))
    return out
