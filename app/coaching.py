"""Experimental, ball-independent 2D pose replay and coaching observations."""
import numpy as np
from app.pose_metrics import angle

LESSONS = {
    "stance": {"title":"Ready stance", "drill":"Practise ready-position shadow footwork; ask a coach to review knee bend and balance.", "review":"pending","source":"https://doi.org/10.3390/app10155203","evidence":"Research on footwork and lower-limb mechanics; no universal ideal knee angle."},
    "arm": {"title":"Forehand coordination", "drill":"Practise slow shadow swings with coordinated torso and arm movement.", "review":"pending","source":"https://doi.org/10.3390/bioengineering9080336","evidence":"Research relates lower-limb coordination to racket motion; the present 2D pipeline does not measure axial rotation or power."},
}
# Heuristic screening parameters, not validated stroke or fault thresholds.
MAX_GAP_S = .18
MOTION_THRESHOLD = 1.2  # projected torso lengths per second
JOINT_ANGLES = {"left_knee":(11,13,15),"right_knee":(12,14,16),"left_elbow":(5,7,9),"right_elbow":(6,8,10)}

def smooth_frames(frames):
    """Median of three nearby observations; never fill an occlusion or bridge a gap."""
    out=[]
    for i,f in enumerate(frames):
        joints=f["joints"]
        if 0<i<len(frames)-1:
            a,z=frames[i-1],frames[i+1]
            if 0<f["t"]-a["t"]<=MAX_GAP_S and 0<z["t"]-f["t"]<=MAX_GAP_S:
                joints=[np.median([a["joints"][k],q,z["joints"][k]],axis=0).tolist()
                        if q is not None and a["joints"][k] is not None and z["joints"][k] is not None else q
                        for k,q in enumerate(joints)]
        out.append({**f,"joints":joints})
    return out

def movement_candidates(frames):
    """Find sustained projected wrist motion, not ball contact or shot classifications."""
    candidates=[]
    for arm,shoulder,wrist in (("left",5,9),("right",6,10)):
        start=end=None
        count=0
        peak=0.
        def flush():
            if count>=2:
                candidates.append({"arm":arm,"start_t":round(start,3),"end_t":round(end,3),
                    "peak_relative_speed":round(peak,2),"label":"arm-motion candidate; not confirmed stroke"})
        for a,z in zip(frames,frames[1:]):
            dt=z["t"]-a["t"]
            pairs=[a["joints"][shoulder],a["joints"][wrist],z["joints"][shoulder],z["joints"][wrist]]
            speed=None
            if 0<dt<=MAX_GAP_S and all(q is not None for q in pairs):
                u,v,w,x=map(np.asarray,pairs)
                speed=float(np.linalg.norm((x-w)-(v-u))/dt)
            if speed is not None and np.isfinite(speed) and speed>=MOTION_THRESHOLD:
                if start is None: start=a["t"]
                end=z["t"]; count+=1; peak=max(peak,speed)
            else:
                flush(); start=end=None; count=0; peak=0.
        flush()
    return sorted(candidates,key=lambda q:q["start_t"])

def observations(frames):
    """Report coverage and measured 2D variability, not normative coaching scores."""
    result={}
    for name in JOINT_ANGLES:
        vals=[f["angles"][name] for f in frames if name in f["angles"]]
        if len(vals)>=5 and len(vals)>=.7*len(frames):
            result[name]={"samples":len(vals),"median_deg":round(float(np.median(vals)),1),
                "p10_deg":round(float(np.percentile(vals,10)),1),"p90_deg":round(float(np.percentile(vals,90)),1)}
    return result

def coaching_prompts(stats, candidates):
    """Coverage-conditioned review prompts, not automated fault diagnoses."""
    prompts=[]
    knees=[k for k in ("left_knee","right_knee") if k in stats]
    if knees:
        prompts.append({"lesson":"stance","evidence_joints":knees,
            "message":"Review the observed knee angles during ready-position practice. Camera projection and task affect these values; no ideal-angle judgment."})
    if candidates:
        prompts.append({"lesson":"arm","evidence_intervals":len(candidates),
            "message":"Review the marked arm-motion intervals with a coach. Confirm the stroke before judging coordination."})
    return prompts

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
            for name,ids in JOINT_ANGLES.items():
                if valid[list(ids)].all():
                    a,b,c=ids; value=angle(xy[a],xy[b],xy[c])
                    if value is not None: angles[name]=round(value,1)
            if frames and p.t<=frames[-1]['t']:
                continue  # segment boundaries can repeat the same timestamp
            frames.append({"t":float(p.t),"joints":joints,"angles":angles})
        frames=smooth_frames(frames)
        candidates=movement_candidates(frames)
        stats=observations(frames)
        # Limit replay size; statistics use all retained observations.
        stride=max(1,(len(frames)+1799)//1800)
        result["players"][side]={"samples":len(frames),"frames":frames[::stride],"movement_candidates":candidates[:500],"observations":stats,"prompts":coaching_prompts(stats,candidates),"replay_stride":stride,"status":"available" if frames else "insufficient visible pose"}
    return result
