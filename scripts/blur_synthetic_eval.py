"""Independent simulator seeds for patch diagnostics only, never real performance."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .blur_infer import load
from .blur_train import simulate


@torch.inference_mode()
def benchmark(path, n=256):
    model=load(path)
    rng=np.random.default_rng(123456)
    positive=hits=negative=fp=0
    errors=[]
    seconds=0.
    for i in range(0,n,4):
        batch=[simulate(rng) for _ in range(min(4,n-i))]
        xs=torch.from_numpy(np.stack([s[0] for s in batch])).contiguous(memory_format=torch.channels_last)
        start=time.perf_counter()
        maps=model(xs)[0].sigmoid()[:,1].numpy()
        seconds+=time.perf_counter()-start
        for pred,(_,truth) in zip(maps,batch):
            y=truth[1]
            mask=pred>=.5
            if y.max()==0:
                negative+=1
                fp+=int(mask.any())
                continue
            positive+=1
            if not mask.any():
                continue
            _,components=cv2.connectedComponents(mask.astype(np.uint8))
            blob=components==components[np.unravel_index(pred.argmax(),pred.shape)]
            center=np.argwhere(blob).mean(0)
            err=float(np.linalg.norm(center-np.argwhere(y>=.5).mean(0)))
            errors.append(err)
            hits+=int(err<=3)
    return dict(samples=n,positive=positive,hits=hits,negative=negative,false_positive=fp,
                median_error=float(np.median(errors)) if errors else None,
                patches_per_second=n/seconds)


if __name__=='__main__':
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('weights',nargs='+',type=Path)
    for path in parser.parse_args().weights:
        print(path.name,json.dumps(benchmark(path)),flush=True)
