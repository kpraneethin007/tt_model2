"""Conservative temporal evidence for ball observations, not a rally classifier."""
import math
from collections import deque

def spatial_filter(candidates,mask):
    h,w=mask.shape
    return [o for o in candidates if math.isfinite(o.x) and math.isfinite(o.y)
            and 0<=o.x<w and 0<=o.y<h and mask[int(o.y),int(o.x)]]

def confirmed_tracklets(tracklets,min_length=5,min_displacement=12):
    """Reject short, stationary and sparse candidate chains before selecting a track."""
    out=[]
    for tr in tracklets:
        if len(tr)<min_length: continue
        span=tr[-1].frame-tr[0].frame+1
        if len(tr)/max(1,span)<.65: continue
        displacement=max(math.hypot(o.x-tr[0].x,o.y-tr[0].y) for o in tr)
        if displacement<min_displacement: continue
        out.append(tr)
    return out

class LiveEvidence:
    """Require three consecutive plausible moving observations; clear immediately on loss."""
    def __init__(self):
        self.history=deque(maxlen=3)
    def update(self,candidates,width):
        if not candidates:
            self.history.clear()
            return []
        if self.history:
            last=self.history[-1]
            candidates=[o for o in candidates if 2<=math.hypot(o.x-last.x,o.y-last.y)<=width*.55]
            if not candidates:
                self.history.clear()
                return []
        self.history.append(max(candidates,key=lambda o:o.score))
        if len(self.history)<3:return []
        if math.hypot(self.history[-1].x-self.history[0].x,self.history[-1].y-self.history[0].y)<8:return []
        return [self.history[-1]]
