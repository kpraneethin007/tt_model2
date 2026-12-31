"""Experimental, ball-independent 2D pose replay and coaching observations."""
import numpy as np
from app.pose_metrics import angle

LESSONS = {
    "stance": {"title":"Ready stance", "drill":"Practise ready-position shadow footwork; ask a coach to review knee bend and balance.", "review":"pending"},
    "arm": {"title":"Forehand coordination", "drill":"Practise slow shadow swings with coordinated torso and arm movement.", "review":"pending"},
}
def coaching_report(poses):
    result={"status":"experimental","dimension":"2D image plane","reference_status":"no coach-approved reference available","lessons":LESSONS,"players":{}}
    for side in ("near","far"):
        frames=[]
        for p in sorted((p for p in poses if p.player==side),key=lambda p:p.t):
            xy=np.asarray(p.keypoints,dtype=float); sc=np.asarray(p.scores,dtype=float)
            if xy.shape!=(17,2) or sc.shape!=(17,) or not np.isfinite(p.t): continue
            valid=(sc>=.5)&np.isfinite(sc)&np.isfinite(xy).all(axis=1)
            if not valid[[5,6,11,12]].all(): continue
            center=xy[[11,12]].mean(axis=0)
            scale=np.linalg.norm(xy[[5,6]].mean(axis=0)-center)
            if not np.isfinite(scale) or scale<1e-6: continue
            normalized=(xy-center)/scale
            joints=[q.tolist() if ok else None for q,ok in zip(normalized,valid)]
            angles={}
            for name,ids in {"left_knee":(11,13,15),"right_knee":(12,14,16),"left_elbow":(5,7,9),"right_elbow":(6,8,10)}.items():
                if valid[list(ids)].all():
                    a,b,c=ids; value=angle(xy[a],xy[b],xy[c])
                    if value is not None: angles[name]=round(value,1)
            frames.append({"t":float(p.t),"joints":joints,"angles":angles})
        # Limit report size; do not interpolate missing observations.
        stride=max(1,(len(frames)+1799)//1800)
        result["players"][side]={"samples":len(frames),"frames":frames[::stride],"status":"available" if frames else "insufficient visible pose"}
    return result
