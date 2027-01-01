"""Offline selected-court measurements. Coordinates use the displayed native raster."""
from collections import deque
import math
import cv2
import numpy as np


def feature(frame):
    return np.min(frame,axis=2).astype(np.uint8)


def register(src, dest):
    """Track background corners; reject implausible camera motion and cuts."""
    xy = cv2.goodFeaturesToTrack(src,180,.015,10)
    if xy is None or len(xy)<10:
        return None
    q, good, _ = cv2.calcOpticalFlowPyrLK(src,dest,xy,None)
    ok = good.ravel().astype(bool)
    if ok.sum()<8:
        return None
    m, mask = cv2.estimateAffinePartial2D(xy[ok],q[ok],ransacReprojThreshold=2.5)
    if m is None or mask.sum()<8 or mask.mean()<.4 or not .88<np.linalg.det(m[:,:2])<1.13:
        return None
    return cv2.warpAffine(src,m,dest.shape[::-1],borderMode=cv2.BORDER_REPLICATE)


def geometry(points):
    a,b=np.asarray(points,float)
    d=b-a
    return dict(center=((a+b)*.5).tolist(),endpoints=[a.tolist(),b.tolist()],
                length=float(np.linalg.norm(d)),angle=math.degrees(math.atan2(d[1],d[0]))%180)


def proposals(frames,roi,anchors,diameter):
    """Use both temporal neighbours, then fit a principal axis at native scale."""
    x,y,w,h=roi
    a,b,c=[feature(f[y:y+h,x:x+w]) for f in frames]
    prev,after=register(a,b),register(c,b)
    if prev is None or after is None:
        return []
    diff=cv2.subtract(b,cv2.min(prev,after))
    motion=(diff>24)&(b>125)&(cv2.subtract(b,cv2.max(prev,after))>9)
    n, labels, stats, _=cv2.connectedComponentsWithStats(motion.astype('uint8'))
    result=[]
    left,right=sorted(anchors)
    for k in range(1,n):
        u,v,r,s,area=stats[k]
        if not .08*diameter**2<=area<=6*diameter**2 or max(r,s)>6*diameter:
            continue
        yy,xx=np.nonzero(labels[v:v+s,u:u+r]==k)
        pts=np.column_stack([xx+u+x,yy+v+y]).astype(float)
        mean=pts.mean(0)
        if not left[0]-w*.08<=mean[0]<=right[0]+w*.08:
            continue
        lane=np.interp(mean[0],[left[0],right[0]],[left[1],right[1]])
        if not -.75*h<=mean[1]-lane<=.45*h:
            continue
        _,_,axes=np.linalg.svd(pts-mean,full_matrices=False)
        if len(axes)<2:
            continue
        along,across=((pts-mean)@axes.T).T
        thick=float(np.ptp(across)+1)
        if not .25*diameter<=thick<=1.9*diameter:
            continue
        span=np.ptp(along)+1
        length=max(0.,span-thick)
        strength=float(diff[yy+v,xx+u].mean())
        score=min(1.,strength/75)*min(thick/diameter,diameter/thick)*min(1.,area/(span*thick)*1.5)
        offset=axes[0]*length*.5
        result.append(dict(**geometry([mean-offset,mean+offset]),score=score,
                           visibility='candidate',interpolated=False))
    return sorted(result,key=lambda p:-p['score'])[:12]


def link(sequence, diameter, fps):
    """Forward/backward dynamic programming on pairs with acceleration penalties."""
    def sweep(items):
        paths={}
        scores=[]
        for i,frame in enumerate(items):
            current={}
            scores.append([0.]*len(frame))
            if i==0:
                continue
            for j,a in enumerate(items[i-1]):
                for k,b in enumerate(frame):
                    delta=np.subtract(b['center'],a['center'])
                    speed=np.linalg.norm(delta)
                    if not diameter*25/fps<speed<diameter*650/fps:
                        continue
                    angle=math.degrees(math.atan2(delta[1],delta[0]))
                    skew=abs(math.sin(math.radians(angle-b['angle']))) if b['length']>diameter else 0.
                    reward=b['score']-.4*skew
                    best=a['score']
                    for (l,m),(score,d) in paths.items():
                        if m!=j:
                            continue
                        err=np.linalg.norm(delta-d)
                        # Table bounce can reverse vertical velocity.
                        if d[1]*delta[1]<0 and d[0]*delta[0]>0:
                            err=min(err,abs(delta[0]-d[0])+.3*abs(delta[1]+d[1]))
                        best=max(best,.85*score-err/(diameter*3+.25*speed))
                    current[j,k]=(best+reward,delta)
                    scores[i][k]=max(scores[i][k],best+reward)
            paths=current
        return scores
    forward=sweep(sequence)
    backward=sweep(sequence[::-1])[::-1]
    selected=[]
    for items,f,b in zip(sequence,forward,backward):
        rank=[p['score']+x+y for p,x,y in zip(items,f,b)]
        if not rank or max(rank)<1.45:
            selected.append(None)
            continue
        k=int(np.argmax(rank))
        # Isolated bright clothing can imitate a launch near a player.
        if not (f[k] or b[k]) or (max(f[k],b[k])<1.25 and items[k]['score']<.55):
            selected.append(None)
            continue
        selected.append(dict(items[k],confidence=min(.99,rank[k]/5)))
    return repair_jumps(selected,sequence,diameter,fps)


def repair_jumps(selected,sequence,diameter,fps):
    """Reconnect short false locks only when both measured velocities agree."""
    result=list(selected)
    limit=diameter*650/fps
    for i in range(2,len(result)-2):
        if not all(result[i-2:i+1]):
            continue
        a,b,c=[np.asarray(p['center']) for p in result[i-2:i+1]]
        if np.linalg.norm(c-b)<=limit or np.linalg.norm(b-a)>limit:
            continue
        for j in range(i+1,min(i+round(fps*.3)+1,len(result)-1)):
            if not result[j] or not result[j+1]:
                continue
            d,e=[np.asarray(p['center']) for p in result[j:j+2]]
            v=(d-b)/(j-i+1)
            if not diameter*25/fps<np.linalg.norm(v)<limit:
                continue
            if max(np.linalg.norm(v-(b-a)),np.linalg.norm(v-(e-d)))>diameter:
                continue
            # Retain only real proposals near the bridge. Missing measurements
            # stay empty for the separate one-frame interpolation stage.
            recovered=[]
            for k in range(i,j):
                predicted=b+(k-i+1)*v
                nearby=[p for p in sequence[k] if p['score']>=.25 and
                        np.linalg.norm(predicted-p['center'])<=diameter]
                best=max(nearby,key=lambda p:p['score'],default=None)
                recovered.append(dict(best,confidence=min(.95,best['score'])) if best else None)
            if sum(bool(p) for p in recovered)*2>len(recovered):
                result[i:j]=recovered
                break
    return result


def fill(track,diameter,fps):
    """Only bridge isolated losses supported by consistent measured velocity."""
    output=list(track)
    for i in range(2,len(track)-2):
        if track[i] or not all(track[j] for j in [i-2,i-1,i+1,i+2]):
            continue
        a,b,c,d=[np.array(track[j]['center']) for j in [i-2,i-1,i+1,i+2]]
        v=(c-b)/2
        if np.linalg.norm(v)>diameter*650/fps:
            continue
        if max(np.linalg.norm(v-(b-a)),np.linalg.norm(v-(d-c)))<diameter*2:
            output[i]=dict(center=((b+c)/2).tolist(),interpolated=True,visibility='inferred',confidence=None)
    return output


def skip_frames(cap, count):
    """Advance a newly opened stream by decode order, even on variable-rate phones."""
    if count < 0:
        raise ValueError('Negative frame offset')
    for _ in range(count):
        if not cap.grab():
            raise ValueError('Frame offset exceeds decoded video')


def scan(path, roi, anchors, diameter, court, count, start=0):
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(cv2.CAP_PROP_FPS)
    window=deque(maxlen=3)
    sequence=[]
    try:
        skip_frames(cap,start)
        for _ in range(count):
            ok,frame=cap.read()
            if not ok:
                break
            window.append(frame)
            if len(window)==3:
                sequence.append(proposals(window,roi,anchors,diameter))
    finally:
        cap.release()
    track=fill(link(sequence,diameter,fps),diameter,fps)
    return [dict(frame=start+i+1,court=court,review='pending',point=p,candidates=sequence[i])
            for i,p in enumerate(track)]
