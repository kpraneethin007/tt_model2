"""Run from the repository root with python -m scripts.blur_train OUTPUT."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from .blur_model import REVISION, build


def line_target(shape, endpoints, sigma=1.3):
    """Soft distance field for an undirected exposure segment, including dots."""
    yy, xx = np.indices(shape, dtype=np.float32)
    a, b = np.asarray(endpoints, dtype=np.float32)
    dx, dy = b-a
    x, y = xx-a[0], yy-a[1]
    t = np.clip((x*dx+y*dy)/max(float(dx*dx+dy*dy), 1e-6), 0, 1)
    return np.exp(-((x-t*dx)**2+(y-t*dy)**2)/(2*sigma**2))


def simulate(rng, h=48, w=64):
    """Three local crops. Integrate a moving sphere over a sub-frame shutter."""
    base = np.full((h,w,3), rng.uniform(20,160,3), np.float32)
    for _ in range(5):
        p = rng.integers([0,0],[w,h],(2,2))
        cv2.line(base, tuple(p[0]), tuple(p[1]), tuple(rng.uniform(20,210,3)), int(rng.integers(1,5)))
    if rng.random() < .7:
        cv2.circle(base, tuple(rng.integers([0,0],[w,h])), int(rng.integers(1,4)), (247,)*3, -1)
    speed = rng.uniform(3,20)
    v = np.array([rng.choice([-1,1])*speed, rng.uniform(-6,6)])
    origin = rng.uniform([w*.36,h*.4],[w*.64,h*.65])
    shutter = rng.uniform(.08,.75)
    radius = rng.uniform(1.2,3.4)
    gravity = rng.uniform(.1,1.3)
    present = rng.random() > .22
    far_court = rng.random() < .55
    images, targets = [], []
    for t in (-1,0,1):
        frame = base.copy()
        target = np.zeros((h,w), np.float32)
        if far_court:
            cv2.circle(frame, (w//2-5*t,5), 1, (235,)*3, -1)
        if present:
            def position(dt):
                return origin + v*dt + [0., .5*gravity*dt*dt]
            endpoints = [position(t+s*shutter/2) for s in (-1,1)]
            target = line_target((h,w), endpoints)
            alpha = np.zeros_like(target)
            for s in np.linspace(-.5,.5,13):
                mask = np.zeros_like(target)
                cv2.circle(mask, tuple(np.rint(position(t+s*shutter)*8).astype(int)),
                           round(radius*8), 1., -1, shift=3)
                alpha += mask/13
            frame += (rng.uniform(218,255)-frame)*alpha[...,None]
        frame = cv2.GaussianBlur(frame,(3,3),.6)
        images.append(np.clip(frame+rng.normal(0,3,frame.shape),0,255).astype(np.float32)/255)
        targets.append(target)
    return np.concatenate(images,2).transpose(2,0,1), np.stack(targets)


def save(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def run(out, steps, seed, resume=False, real=None):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = dict(seed=seed, revision=REVISION, init='random', batch=4, lr=.0008,
                  device=device, real_digest=real.digest if real else None)
    if real is not None and real.pilot:
        config['scope'] = 'single_session_training_only'
    model = build().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    path = out/'latest.pt'
    start = 0
    if resume:
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['config'] != config:
            raise ValueError('Resume configuration mismatch')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start = state['step']
    elif path.exists():
        raise FileExistsError('Use --resume or a new directory')
    if steps <= start:
        raise ValueError('Steps must exceed completed steps')
    print(config, flush=True)
    history = []
    for step in range(start+1,steps+1):
        rng = np.random.default_rng([seed,step])
        batch = [simulate(rng) for _ in range(4)]
        if real is not None:
            batch[:2] = [real.sample(rng) for _ in range(2)]
        x,y = (torch.from_numpy(np.stack(a)).float().to(device) for a in zip(*batch))
        logits = model(x.contiguous(memory_format=torch.channels_last))[0]
        valid = y >= 0
        target = y.clamp_min(0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
        loss = (bce*(1+25*target))[valid].mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        history.append(loss.item())
        if step % 25 == 0 or step == steps:
            state = dict(config=config,step=step,model=model.state_dict(),optimizer=opt.state_dict())
            save(path,state)
            save(out/'weights.pt', {k:v for k,v in state.items() if k!='optimizer'})
            record = dict(step=step, mean_loss=float(np.mean(history)))
            print(record, flush=True)
            with (out/'history.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
            history.clear()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--seed',type=int,default=310)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--real',nargs=3,metavar=('VIDEOS','LEDGER','MANIFEST'))
    p.add_argument('--pilot', action='store_true',
                   help='Single-session development only. Requires a training-only ledger.')
    args = p.parse_args()
    if args.pilot and not args.real:
        p.error('--pilot requires --real')
    data = None
    if args.real:
        from .blur_data import RealCrops
        data = RealCrops(*args.real, pilot=args.pilot)
    run(args.out,args.steps,args.seed,args.resume,data)
