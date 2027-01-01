"""Shared window contract for offline training and optional local inference."""
import numpy as np
import torch
from torch import nn

STROKE = ('drive','loop','smash','push','block','flick','serve','chop','lob','non_stroke')
HAND = ('forehand','backhand')
SPIN = ('topspin','backspin','sidespin_left','sidespin_right','low_spin','mixed')
# Each landmark contributes normalized x, y and a presence bit.
# 17 body points, racket center/tip/handle, ball, acoustic flux/centroid.
WIDTH=67
LENGTH=15


def features(frames,peak):
    """Resample at 10Hz, dropping stale measurements instead of interpolating."""
    out=np.zeros((LENGTH,WIDTH),np.float32)
    for i,t in enumerate(peak+(np.arange(LENGTH)-7)/10):
        f=min(frames,key=lambda r:abs(r['t']-t),default=None)
        if not f or abs(f['t']-t)>.051:
            continue
        for j,p in enumerate(f['joints']+f['racket_points']+[f['ball'],f['audio']]):
            if p is not None and np.isfinite(p).all():
                out[i,j*3:j*3+3]=[*p,1]
        out[i,-1]=1
    return out


class StrokeNet(nn.Module):
    def __init__(self,architecture='tcn'):
        super().__init__()
        self.architecture=architecture
        if architecture=='tcn':
            layers=[]
            for d in (1,2,4):
                layers.extend([nn.Conv1d(WIDTH if d==1 else 48,48,3,dilation=d,padding=d),nn.GELU()])
            self.encoder=nn.Sequential(*layers)
        elif architecture=='transformer':
            self.input=nn.Linear(WIDTH,48)
            self.position=nn.Parameter(torch.randn(1,LENGTH,48)*.02)
            self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(
                48,4,96,dropout=.1,batch_first=True),2,enable_nested_tensor=False)
        else:
            raise ValueError('Unsupported architecture')
        self.stroke=nn.Linear(48,len(STROKE))
        self.hand=nn.Linear(48,len(HAND))
        self.spin=SpinNet()

    def forward(self,x):
        valid=x[:,:,-1]>0
        if self.architecture=='tcn':
            encoded=self.encoder(x.transpose(1,2)).transpose(1,2)
        else:
            mask=~valid
            mask[~valid.any(1),0]=False
            encoded=self.encoder(self.input(x)+self.position,src_key_padding_mask=mask)
        z=(encoded*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True).clamp(min=1)
        return self.stroke(z),self.hand(z),self.spin(z)


class SpinNet(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(48,32),nn.GELU(),nn.Linear(32,len(SPIN)))


def spin_target(row):
    if row['spin']==['unknown'] or row['spin_evidence'] not in ('controlled_drill','coach_review','instrumented'):
        return None
    labels=set(row['spin'])
    if len(labels)>1:
        labels.add('mixed')
    return [float(k in labels) for k in SPIN]


def spin_labels(probs,threshold):
    labels=[name for name,p in zip(SPIN,probs) if p>=threshold]
    s=set(labels)
    if not s or {'topspin','backspin'}<=s or {'sidespin_left','sidespin_right'}<=s or ('low_spin' in s and len(s)>1):
        return ['unknown']
    if len(s)>1 and 'mixed' not in s:
        labels.append('mixed')
    return labels


@torch.inference_mode()
def predict(model,x,heads,threshold=.8):
    result=dict(stroke='unknown',hand='unknown',spin=['unknown'],scores={})
    if model is None or x[:,-1].sum()<5 or x[:,2:51:3].sum()<25:
        return result
    a,b,c=model(torch.tensor(x[None]))
    for key,names,logits in [('stroke',STROKE,a),('hand',HAND,b)]:
        if key not in heads:
            continue
        score,index=logits[0].softmax(0).max(0)
        result['scores'][key]=float(score)
        if score>=threshold:
            result[key]=names[index]
    if result['stroke'] in ('unknown','non_stroke'):
        result['hand']='unknown'
    elif 'spin' in heads and x[:,53].any() and (x[:,62].any() or x[:,65].any()):
        probs=c[0].sigmoid().tolist()
        result['spin']=spin_labels(probs,threshold)
        result['scores']['spin']=dict(zip(SPIN,probs))
    return result
