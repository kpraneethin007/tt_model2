"""Order convex table corners using opposite edge lengths, independent of image rotation.

Perspective can make the length axis ambiguous; manual calibration remains authoritative.
"""
import numpy as np

def order_corners(points):
    p=np.asarray(points,dtype=float).reshape(4,2)
    center=p.mean(axis=0)
    p=p[np.argsort(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))]
    lengths=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
    if min(lengths)<12:return None
    # Opposite shorter edges are presumed to be the table ends.
    axis=0 if lengths[0]+lengths[2]<lengths[1]+lengths[3] else 1
    ends=[axis,(axis+2)%4]
    first=max(ends,key=lambda i:(p[i,1]+p[(i+1)%4,1],-p[i,0]-p[(i+1)%4,0]))
    return np.roll(p,-first,axis=0)
