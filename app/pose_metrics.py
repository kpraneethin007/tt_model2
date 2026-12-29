"""Confidence-gated 2D joint angles and image-plane movement; no metric distance claims."""
import numpy as np

JOINTS={"left_elbow":(5,7,9),"right_elbow":(6,8,10),"left_knee":(11,13,15),"right_knee":(12,14,16)}

def angle(a,b,c):
    u=np.asarray(a)-b
    v=np.asarray(c)-b
    denom=np.linalg.norm(u)*np.linalg.norm(v)
    if denom<1e-8 or not np.isfinite(denom): return None
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/denom,-1,1))))

def summarize_poses(poses):
    result={}
    for side in ("near","far"):
        samples=sorted((p for p in poses if p.player==side),key=lambda p:p.t)
        joints={k:[] for k in JOINTS}
        positions=[]
        for p in samples:
            for k,(a,b,c) in JOINTS.items():
                if min(p.scores[[a,b,c]])>=.5:
                    v=angle(p.keypoints[a],p.keypoints[b],p.keypoints[c])
                    if v is not None: joints[k].append({"t":round(p.t,3),"degrees":round(v,1)})
            if min(p.scores[[11,12]])>=.5:
                xy=np.mean(p.keypoints[[11,12]],axis=0)
                if np.isfinite(xy).all(): positions.append({"t":round(p.t,3),"x":float(xy[0]),"y":float(xy[1])})
        result[side]={"samples":len(samples),"positions":positions,"angles":joints,
            "mean_angles":{k:round(float(np.mean([v["degrees"] for v in vals])),1) for k,vals in joints.items() if vals}}
    return result
