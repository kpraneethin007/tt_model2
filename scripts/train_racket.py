"""Randomly initialized wrist crop baseline. Synthetic data is a software diagnostic."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from app.racket import RacketNet, decode, tensor
from app.shot_intelligence import validate_manifest


def target(points,mask):
    y,x=np.mgrid[:64,:64]
    maps=np.zeros((4,64,64),np.float32)
    if points is not None:
        for channel,(u,v) in zip(maps,points):
            channel[:]=np.exp(-((x-u)**2+(y-v)**2)/8)
    maps[3]=mask
    return maps


def simulate(rng):
    img=np.full((64,64,3),rng.integers(20,215,3),np.uint8)
    for _ in range(4):
        cv2.line(img,tuple(rng.integers(0,64,2)),tuple(rng.integers(0,64,2)),
                 rng.integers(0,255,3).tolist(),int(rng.integers(1,6)))
    angle=rng.uniform(-np.pi,np.pi)
    direction=np.array([np.cos(angle),np.sin(angle)])
    handle=rng.integers(28,37,2)
    center=handle+direction*rng.uniform(10,17)
    tip=center+direction*8
    coords=[tuple(np.rint(x).astype(int)) for x in (center,tip,handle)]
    mask=np.zeros((64,64),np.uint8)
    visible=rng.random()>.2
    if visible:
        axes=(8,int(rng.integers(3,8)))
        cv2.line(img,coords[2],coords[0],(65,122,185),3)
        color=(25,30,190) if rng.random()<.5 else (22,21,26)
        cv2.ellipse(img,coords[0],axes,np.degrees(angle),0,360,color,-1)
        cv2.ellipse(mask,coords[0],axes,np.degrees(angle),0,360,1,-1)
    cv2.circle(img,coords[2],4,(100,150,199),-1)
    img=cv2.GaussianBlur(img,(5,5),rng.uniform(.3,1.6))
    return img,target(coords if visible else None,mask)


def real_samples(manifest):
    rows=json.loads(manifest.read_text())
    validate_manifest(rows)
    result={k:[] for k in ('train','val','test')}
    seen={}
    for r in rows:
        if r['visibility'] in ('unknown','occluded'):
            continue
        if r['review']!='accepted' or not r.get('sha256') or not r.get('player_id'):
            raise ValueError('Reviewed source, digest and player ID required')
        img=cv2.imread(str(manifest.parent/r['crop']))
        if img.shape!=(64,64,3):
            raise ValueError('Expected a 64 pixel wrist crop')
        digest=img.tobytes()
        if seen.setdefault(digest,r['split'])!=r['split']:
            raise ValueError('Crop leakage')
        mask=np.zeros((64,64),np.uint8)
        points=None
        if r['visibility']=='visible':
            points=np.array([r[k] for k in ('center','tip','handle')])
            if points.shape!=(3,2) or not ((points>=0)&(points<64)).all():
                raise ValueError('Invalid landmarks')
            outline=np.asarray(r['outline'])
            if (outline.ndim!=2 or outline.shape[1]!=2 or len(outline)<3
                    or not ((outline>=0)&(outline<64)).all()):
                raise ValueError('Invalid outline')
            cv2.fillPoly(mask,[outline.astype(np.int32)],1)
        elif r['visibility']!='absent':
            raise ValueError('Invalid visibility')
        result[r['split']].append((img,target(points,mask)))
    return result


@torch.no_grad()
def evaluate(model,samples):
    errors=[]
    tp=fp=visible=0
    start=time.perf_counter()
    for img,y in samples:
        p=decode(model(tensor([img]))[0].sigmoid().numpy(),[32,32],64)
        if y[0].max():
            visible+=1
            if 'center' in p:
                tp+=1
                errors.append(float(np.linalg.norm(np.array(p['center'])-np.unravel_index(y[0].argmax(),y[0].shape)[::-1])))
        elif 'center' in p:
            fp+=1
    return dict(n=len(samples),visible=visible,reported_visible=tp,false_visible=fp,
                median_center_error_crop_px=float(np.median(errors)) if errors else None,
                ms_per_crop=1000*(time.perf_counter()-start)/len(samples))


def train(out,steps,manifest=None):
    torch.manual_seed(80)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rng=np.random.default_rng(80)
    data=real_samples(manifest) if manifest else None
    if data and not all(any(y[0].max() for _,y in rows) for rows in data.values()):
        raise ValueError('Need independent reviewed splits')
    model=RacketNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    out.mkdir(parents=True,exist_ok=True)
    for step in range(1,steps+1):
        samples=[data['train'][rng.integers(len(data['train']))] if data and i<6 else simulate(rng) for i in range(12)]
        x,y=zip(*samples)
        logits=model(tensor(x))
        truth=torch.from_numpy(np.stack(y))
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,truth,weight=1+25*truth)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%50==0 or step==steps:
            print(step,float(loss.detach()),flush=True)
            torch.save(dict(step=step,scope='reviewed' if data else 'synthetic',model=model.state_dict(),
                            optimizer=opt.state_dict(),seed=80),out/'racket.pt')
    model.eval()
    test=np.random.default_rng(81)
    report={k:evaluate(model,data[k]) for k in ('val','test')} if data else dict(synthetic=evaluate(model,[simulate(test) for _ in range(128)]))
    (out/'racket-metrics.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--steps',type=int,default=300)
    parser.add_argument('--manifest',type=Path)
    args=parser.parse_args()
    train(args.out,args.steps,args.manifest)
