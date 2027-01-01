"""Masked multi-task training with player/session disjoint evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from app.shot_intelligence import validate_manifest
from app.shot_models import HAND,STROKE,SPIN,StrokeNet,features,spin_target,spin_labels


def classification(labels,truth,prob,threshold=.8):
    if not len(truth):
        return None
    matrix=np.zeros((len(labels),len(labels)+1),int)
    correct=[]
    for y,p in zip(truth,prob):
        j=int(np.argmax(p))
        correct.append(j==y)
        matrix[y,j if max(p)>=threshold else -1]+=1
    bins=np.minimum((prob.max(1)*10).astype(int),9)
    ece=sum(float(abs(np.mean(np.array(correct)[bins==i])-np.mean(prob.max(1)[bins==i])))*
            float(np.mean(bins==i)) for i in set(bins))
    metrics={}
    f1=[]
    for i,name in enumerate(labels):
        n=int(matrix[i].sum())
        k=int(matrix[:,i].sum())
        hits=int(matrix[i,i])
        metrics[name]=dict(n=n,precision=hits/k if k else None,recall=hits/n if n else None)
        if n:
            f1.append(2*hits/(n+k))
    return dict(labels=list(labels)+['abstain'],matrix=matrix.tolist(),classes=metrics,
                supported_macro_f1=float(np.mean(f1)),coverage=float(1-matrix[:,-1].sum()/len(truth)),
                top_label_ece=ece)


def contact_metrics(pred,actual,tolerance=.1):
    remaining=list(actual)
    errors=[]
    for p in sorted(pred):
        if remaining:
            a=min(remaining,key=lambda t:abs(p-t))
            if abs(p-a)<=tolerance:
                errors.append(abs(p-a))
                remaining.remove(a)
    return dict(matches=len(errors),misses=len(remaining),extra=len(pred)-len(errors),
                mae_ms=float(np.mean(errors)*1000) if errors else None)


def read(path,pilot):
    rows=json.loads(path.read_text())
    validate_manifest(rows)
    if {r['split'] for r in rows}!=({'train'} if pilot else {'train','test','val'}):
        raise ValueError('Missing independent splits or invalid pilot')
    seen={}
    data=[]
    for r in rows:
        if not r.get('player_id') or not r.get('sha256') or r.get('review')!=('provisional' if pilot else 'accepted'):
            raise ValueError('Require player identity, source hash and review')
        if r['spin']!=['unknown'] and (not str(r.get('evidence_id') or '').strip() or pilot):
            raise ValueError('Missing verified spin record')
        t=r['peak_s']
        if not r['start_s']<=t<=r['end_s']:
            raise ValueError('Peak outside annotation')
        frames=json.loads((path.parent/r['features']).read_text())
        x=features(frames,t)
        if x[:,-1].sum()<5:
            raise ValueError('Too little motion context')
        digest=hashlib.sha256(x.tobytes()).hexdigest()
        if seen.setdefault(digest,r['split'])!=r['split']:
            raise ValueError('Feature leakage')
        data.append((r,x))
    return data


def targets(rows,labels,key):
    return torch.tensor([labels.index(r[key]) if r[key] in labels else -1 for r in rows])


def train(path,out,architecture,steps,pilot):
    torch.manual_seed(801)
    torch.set_num_threads(1)
    data=read(path,pilot)
    rows,x=zip(*[(r,x) for r,x in data if r['split']=='train'])
    X=torch.tensor(np.stack(x))
    targets_s=targets(rows,STROKE,'stroke')
    targets_h=targets(rows,HAND,'hand')
    spin=[spin_target(r) for r in rows]
    verified=torch.tensor([v is not None for v in spin])
    target_spin=torch.tensor([v or [0.]*len(SPIN) for v in spin])
    net=StrokeNet(architecture)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    heads=[]
    for i in range(steps):
        idx=torch.randint(len(rows),(min(32,len(rows)),))
        batch=X[idx].clone()
        for a,b in [(51,60),(60,63),(63,66)]:
            batch[torch.rand(len(idx))<.25,:,a:b]=0
        a,b,c=net(batch)
        losses=[]
        for key,pred,y in [('stroke',a,targets_s[idx]),('hand',b,targets_h[idx])]:
            if (y>=0).any():
                losses.append(F.cross_entropy(pred,y,ignore_index=-1))
                if key not in heads:
                    heads.append(key)
        mask=verified[idx]
        if mask.any():
            losses.append(F.binary_cross_entropy_with_logits(c[mask],target_spin[idx][mask]))
            if 'spin' not in heads:
                heads.append('spin')
        if not losses:
            continue
        opt.zero_grad()
        loss=sum(losses)
        loss.backward()
        opt.step()
    if not heads:
        raise ValueError('No supervised observations')
    out.mkdir(exist_ok=True,parents=True)
    net.eval()
    report=dict(architecture=architecture,heads=heads,training_windows=len(rows),scope='pilot' if pilot else 'evaluation')
    torch.save(dict(**report,steps=steps,seed=801,model=net.state_dict(),optimizer=opt.state_dict(),
                    digest=hashlib.sha256(path.read_bytes()).hexdigest()),out/(architecture+'.pt'))
    with torch.no_grad():
        for split in (['train'] if pilot else ['val','test']):
            rs,xs=zip(*[(r,x) for r,x in data if r['split']==split])
            ts=torch.tensor(np.stack(xs))
            tic=time.perf_counter()
            a,b,c=net(ts)
            result={'ms_per_window':1000*(time.perf_counter()-tic)/len(rs)}
            if not pilot:
                for name,labels,pred in [('stroke',STROKE,a),('hand',HAND,b)]:
                    y=targets(rs,labels,name)
                    result[name]=classification(labels,y[y>=0].tolist(),pred[y>=0].softmax(1).numpy()) if name in heads else None
                pairs=[(spin_target(r),p) for r,p in zip(rs,c.sigmoid().numpy()) if spin_target(r)!=None]
                result['spin_exact_match']=float(np.mean([set(spin_labels(p,.8))=={s for s,v in zip(SPIN,y) if v}
                    for y,p in pairs])) if pairs and 'spin' in heads else None
            report[split]=result
    (out/(architecture+'.json')).write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--steps',type=int,default=100)
    args=parser.parse_args()
    for arch in ('tcn','transformer'):
        print(train(args.manifest,args.output,arch,args.steps,args.pilot))
