import numpy as np

def box_iou(a, b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1])
    x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    union=area_a+area_b-inter
    return inter/union if union>0 else 0.0

class IoUTracker:
    """Greedy IoU tracker baseline; not ByteTrack."""
    def __init__(self, iou_threshold=0.20, max_age=8):
        self.iou_threshold=float(iou_threshold); self.max_age=int(max_age)
        self.next_id=1; self.tracks={}

    def update(self, boxes):
        boxes=np.asarray(boxes,dtype=np.float32).reshape(-1,4)
        for t in self.tracks.values(): t["age"]+=1
        candidates=[]
        for tid,t in self.tracks.items():
            for j,b in enumerate(boxes):
                score=box_iou(t["box"],b)
                if score>=self.iou_threshold: candidates.append((score,tid,j))
        candidates.sort(reverse=True)
        used_tracks=set(); unmatched=set(range(len(boxes)))
        for score,tid,j in candidates:
            if tid not in used_tracks and j in unmatched:
                self.tracks[tid]={"box":boxes[j].copy(),"age":0}
                used_tracks.add(tid); unmatched.remove(j)
        for j in sorted(unmatched):
            tid=self.next_id; self.next_id+=1
            self.tracks[tid]={"box":boxes[j].copy(),"age":0}
        for tid in list(self.tracks):
            if self.tracks[tid]["age"]>self.max_age: del self.tracks[tid]
        return [{"id":int(tid),"xyxy":t["box"].tolist()}
                for tid,t in self.tracks.items() if t["age"]==0]
