"""Order convex table corners for end-on views and rotated rectangles.

Perspective can make the length axis ambiguous; manual calibration remains authoritative.
"""
import numpy as np


def order_corners(points):
    p = np.asarray(points, dtype=float).reshape(4, 2)
    if not np.isfinite(p).all():
        return None
    center = p.mean(axis=0)
    # Counterclockwise in image coordinates: near-left, near-right,
    # far-right, far-left when the near edge is at the bottom.
    p = p[np.argsort(-np.arctan2(p[:, 1]-center[1], p[:, 0]-center[0]))]
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) < 12:
        return None
    unit = edges / lengths[:, None]
    # For strongly converging side lines in an end-on view, projected edge
    # lengths can be misleading: prefer the much more parallel opposite pair.
    parallel_error = np.arccos(np.clip(np.abs([unit[0] @ unit[2], unit[1] @ unit[3]]), 0., 1.))
    if min(parallel_error) < np.radians(10) and abs(parallel_error[0]-parallel_error[1]) > np.radians(15):
        axis = int(np.argmin(parallel_error))
    else:
        # Near-affine or ambiguous views: shorter opposite edges are presumed ends.
        axis = 0 if lengths[0]+lengths[2] < lengths[1]+lengths[3] else 1
    ends = [axis, (axis+2)%4]
    first = max(ends, key=lambda i: (p[i,1]+p[(i+1)%4,1], -p[i,0]-p[(i+1)%4,0]))
    return np.roll(p, -first, axis=0)
