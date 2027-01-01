"""Real crop adapter. Only a signed-off ledger and a reviewed manifest can feed it."""
import csv
import hashlib
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .blur_preflight import preflight
from .validate_blur_manifest import validate


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class RealCrops:
    def __init__(self, root, ledger, manifest, *, pilot=False):
        preflight(root, ledger, pilot=pilot)
        self.pilot = pilot
        validate(manifest)
        self.digest = hashlib.sha256(Path(ledger).read_bytes()+b'\0'+Path(manifest).read_bytes()).hexdigest()
        approved = {r['video']:r for r in read(ledger)}
        by_video = {}
        for row in read(manifest):
            source = approved.get(row['video'])
            if not source or (row['session'],row['split'],row['permission']) != (
                    source['session_group'],source['split'],source['permission_record']):
                raise ValueError('Manifest does not match approval ledger')
            if row['split']!='train' or row['state'] in ('unknown','occluded'):
                continue
            if row.get('review') != ('pilot_visual' if pilot else 'accepted') or not row.get('court'):
                raise ValueError('Review does not match training mode or missing court')
            by_video.setdefault(row['video'],{})[int(row['frame'])] = row
        self.samples = []
        for name, labels in by_video.items():
            cap = cv2.VideoCapture(str(Path(root)/name))
            window = deque(maxlen=3)
            try:
                for i in range(max(labels)+1):
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError('Missing reviewed frame')
                    window.append(image)
                    if i not in labels or i<2:
                        continue
                    row = labels[i]
                    h,w = image.shape[:2]
                    if (w,h)!=(int(row['width']),int(row['height'])):
                        raise ValueError('Coordinate raster mismatch')
                    # A camera cut or different target invalidates earlier supervision.
                    points = None
                    if row['state']=='visible':
                        points = np.array([[float(row['x'+n]),float(row['y'+n])] for n in '12'])
                        x,y = points.mean(0)
                    else:
                        x,y = w/2,h/2
                    scale = min(1., 640/w)
                    if h*scale<48 or w*scale<64:
                        raise ValueError('Crop too small')
                    tx = np.clip(32-scale*x,64-scale*w,0)
                    ty = np.clip(24-scale*y,48-scale*h,0)
                    transform = np.array([[scale,0,tx],[0,scale,ty]])
                    triplet = np.stack([cv2.warpAffine(f,transform,(64,48)) for f in window])
                    local = None if points is None else points*scale+[tx,ty]
                    self.samples.append((triplet,local))
            finally:
                cap.release()
        if not any(p is not None for _,p in self.samples):
            raise ValueError('No usable visible training triplets')

    def sample(self,rng):
        from .blur_train import line_target
        frames,points = self.samples[rng.integers(len(self.samples))]
        dx,dy = rng.integers(-8,9,2)
        x = np.concatenate([cv2.warpAffine(f,np.float32([[1,0,dx],[0,1,dy]]),(64,48),
                            borderMode=cv2.BORDER_REFLECT) for f in frames],axis=2)
        target = np.full((3,48,64),-1,np.float32)
        target[-1] = 0 if points is None else line_target((48,64),points+[dx,dy])
        return x.transpose(2,0,1).astype(np.float32)/255, target
