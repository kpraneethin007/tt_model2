"""Development only. Center supervision does not imply tip or handle labels."""
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
import torch

from app.racket import RacketNet,tensor
from scripts.train_racket import simulate


def train(root,steps=180):
    torch.set_num_threads(2)
    torch.manual_seed(82)
    cv2.setNumThreads(1)
    rng=np.random.default_rng(82)
    labels=json.loads((root/'manual-centers.json').read_text())
    model=RacketNet()
    model.load_state_dict(torch.load(root/'models/racket.pt',weights_only=True)['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0008)
    samples=[]
    for idx,xy in labels.items():
        img=cv2.imread(str(root/f'crop{int(idx)}.png'))
        u,v=np.array(xy)/2
        y,x=np.mgrid[:64,:64]
        target=np.full((4,64,64),-1,np.float32)
        target[0]=np.exp(-((x-u)**2+(y-v)**2)/8)
        samples.append((img,target))
    for step in range(1,steps+1):
        batch=[simulate(rng) for _ in range(6)]
        for _ in range(6):
            img,target=samples[rng.integers(len(samples))]
            theta=rng.uniform(-30,30)
            m=cv2.getRotationMatrix2D((32,32),theta,rng.uniform(.85,1.1))
            crop=cv2.warpAffine(img,m,(64,64),borderMode=cv2.BORDER_REFLECT)
            maps=cv2.warpAffine(target.transpose(1,2,0),m,(64,64),borderValue=(-1,)*4)
            if rng.random()<.5:
                crop,maps=crop[:,::-1],maps[:,::-1]
            batch.append((crop,maps.transpose(2,0,1)))
        x,y=zip(*batch)
        z=model(tensor(x))
        truth=torch.tensor(np.stack(y))
        keep=truth>=0
        loss=torch.nn.functional.binary_cross_entropy_with_logits(z[keep],truth[keep],weight=1+25*truth[keep])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%30==0 or step==steps:
            print(step,float(loss.detach()),flush=True)
            torch.save(dict(scope='development_center_only',model=model.state_dict(),
                       step=step,seed=82,optimizer=opt.state_dict()),root/'models/center.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    train(p.parse_args().root)
