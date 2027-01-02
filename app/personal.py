"""Within-player comparisons of observed, hip-centred 2D movement windows."""
import json
import os
from pathlib import Path
from statistics import median, pstdev

import numpy as np
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
from .coach_ai import compare_reference, knowledge, PRACTICE


class Practice(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    indices: list[int] = Field(min_length=1, max_length=24)
    arm: Literal['right', 'left']
    hand: Literal['forehand', 'backhand']
    stroke: str
    level: Literal['beginner', 'intermediate', 'advanced']
    grip: Literal['shakehand', 'penhold', 'other']
    style: Literal['attack', 'defence', 'all-round']
    feed: Literal['steady', 'variable', 'serve', 'shadow']
    limited: bool
    confirmed: Literal[True]


def window(frames, arm):
    """Reject missing arm data, long gaps and overly long sequences before DTW."""
    ids = [5, 7, 9] if arm == 'left' else [6, 8, 10]
    if not 3 <= len(frames) <= 60:
        return None
    for i, f in enumerate(frames):
        if not np.isfinite(f['t']) or (i and not 0 < f['t']-frames[i-1]['t'] <= .18):
            return None
        points = f['joints']
        if len(points) != 17 or any(points[k] is None for k in ids+[5,6,11,12]):
            return None
        if any(q is not None and (len(q) != 2 or not np.isfinite(q).all() or max(map(abs,q))>8)
               for q in points):
            return None
    return np.array([[f['joints'][i] for i in ids] for f in frames], dtype=float)


def align(a, b):
    """Constrained DTW on torso-normalized shoulder, elbow and wrist positions."""
    n,m = len(a),len(b)
    if max(n,m) > 2*min(n,m):
        return None
    distances = np.linalg.norm(a[:,None]-b[None,:],axis=-1).mean(axis=-1)
    cost = np.full((n+1,m+1),np.inf)
    cost[0,0] = 0
    back = {}
    for i in range(1,n+1):
        for j in range(1,m+1):
            if abs((i-1)/(n-1)-(j-1)/(m-1)) > .35:
                continue
            prev = min(((i-1,j-1),(i-1,j),(i,j-1)),key=lambda p:cost[p])
            cost[i,j] = distances[i-1,j-1] + cost[prev]
            back[i,j] = prev
    if not np.isfinite(cost[n,m]):
        return None
    path = []
    i,j = n,m
    while i and j:
        path.append([i-1,j-1])
        i,j = back[i,j]
    # Similarity Procrustes residual for visualization only. Never reflect or
    # replace image-plane excursion measurements with the fitted values.
    path.reverse()
    x = np.concatenate([a[i] for i,_ in path])
    y = np.concatenate([b[j] for _,j in path])
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    residual = None
    if min(np.linalg.norm(x),np.linalg.norm(y)) > 1e-6:
        u,_,vt = np.linalg.svd(y.T @ x)
        rotation = u @ np.diag([1,np.linalg.det(u @ vt)]) @ vt
        rotated = y @ rotation
        scale = np.sum(rotated*x)/np.sum(y*y)
        residual = round(float(np.linalg.norm(rotated*scale-x)/np.linalg.norm(x)),4)
    return dict(path=path,distance=round(float(cost[n,m]/len(path)),4),shape_residual=residual)


def reviewed_rules():
    directory = os.environ.get('RALLYSENSE_SHOT_MODELS')
    if not directory:
        return []
    config = json.loads((Path(directory)/'approved.json').read_text())
    return config.get('personal_references',[])


def world_reference(rule):
    """Include only approved, timestamp-aligned XYZ from the same demonstration."""
    world = rule.get('world')
    if not world or world.get('schema')!='rallysense-world-pose-v1':
        return None
    frames = world['frames']
    if not 3 <= len(frames) <= 120:
        return None
    if (abs(frames[0]['t']-rule['frames'][0]['t'])>.1 or
            abs(frames[-1]['t']-rule['frames'][-1]['t'])>.1):
        return None
    for i,f in enumerate(frames):
        if not np.isfinite(f['t']) or (i and not 0<f['t']-frames[i-1]['t']<=.18):
            return None
        j = f['joints']
        if len(j)!=17 or any(j[k] is None for k in (5,6,11,12)):
            return None
        if any(q is not None and (len(q)!=3 or not np.isfinite(q).all() or
                   max(map(abs,q))>=10) for q in j):
            return None
    return dict(schema=world['schema'],frames=[dict(t=f['t'],joints=f['joints']) for f in frames])


def reviewed(shot, practice, motion, rules):
    """Exact reviewed context. Never convert a self-labelled stroke into a diagnosis."""
    if practice.limited or shot['stroke']!=practice.stroke or shot['hand']!=practice.hand:
        return None
    matches = []
    for rule in rules:
        try:
            if any(rule.get(k)!=getattr(practice,k) for k in ('arm','level','grip','style','feed')):
                continue
            if not isinstance(rule,dict) or any(
                not isinstance(rule.get(k),str) or not rule[k].strip()
                for k in ('review_id','source','coach','reference_animation','correction',
                          'drill','why','permission_id','metric')):
                continue
            if rule.get('approval')!='approved' or rule.get('view')!=shot['view']:
                continue
            if rule.get('rights')!='cleared' or not rule.get('permission_id'):
                continue
            points = window(rule['frames'],practice.arm)
            if points is None:
                continue
            match = align(motion,points)
            limit = float(rule['max_distance'])
            if not match or not 0 < limit <= 1 or match['distance']>limit:
                continue
            correction = compare_reference(shot,[rule])
            if correction:
                frames = [dict(t=f['t'],joints=f['joints']) for f in rule['frames']]
                matches.append(dict(**match,reference=frames,correction=correction,
                                    world=world_reference(rule)))
        except (ValueError,TypeError,KeyError,IndexError,AttributeError):
            continue
    # Contradictory advice should go back to a reviewer.
    if len({tuple(m['correction'][k] for k in ('metric','correction','drill','why'))
            for m in matches})>1:
        return None
    return min(matches,key=lambda m:m['distance'],default=None)


def practice_review(report, practice):
    if (practice.feed=='serve') != (practice.stroke=='serve') and practice.feed!='shadow':
        raise ValueError('Choose serve conditions for a serve, or shadow practice.')
    if practice.stroke not in PRACTICE or len(set(practice.indices))!=len(practice.indices):
        raise ValueError('Choose a stroke and distinct movements.')
    if report.get('view') not in ('side','diagonal','rear','overhead'):
        raise ValueError('Select a camera view before analysis.')
    shots = report['shots']
    if any(i<0 or i>=len(shots) for i in practice.indices):
        raise ValueError('Movement unavailable.')
    rows = [shots[i] for i in practice.indices]
    if len({r['player'] for r in rows})!=1:
        raise ValueError('Select one player at a time.')
    for s in rows:
        if (s['arm']!=practice.arm or s['stroke'] not in ('unknown',practice.stroke)
                or s['hand'] not in ('unknown',practice.hand)):
            raise ValueError('Check the playing arm and stroke selection.')
    ordered = sorted(rows,key=lambda s:s['start'])
    if any(x['end']>y['start'] for x,y in zip(ordered,ordered[1:])):
        raise ValueError('Select non-overlapping repetitions.')
    metrics = {}
    for s in rows:
        for name in ('duration_s','recovery_s','peak_speed','preparation_s'):
            if s.get(name) is not None:
                metrics.setdefault(name,[]).append(s[name])
        for name,values in s['metrics'].items():
            metrics.setdefault(name+'_excursion',[]).append(values['max']-values['min'])
    signals = [window(s.get('motion',[]),practice.arm) for s in rows]
    if any(a is None or s['wrist_coverage']<.8 for a,s in zip(signals,rows)):
        raise ValueError('Choose shorter movements with a continuously visible playing arm.')
    stats = {k:dict(n=len(v),median=round(median(v),3),sd=round(pstdev(v),3))
             for k,v in metrics.items() if len(v)>=3}
    # Compare each repeat with the first user-selected movement, never an ideal.
    comparisons = []
    for i, other in enumerate(signals[1:],1):
        match = align(signals[0],other)
        if match:
            comparisons.append(dict(**match,index=practice.indices[i]))
    lesson = next(k for k in knowledge() if k['id']==practice.hand+'_'+practice.stroke)
    candidate = None
    if {'stroke','hand'}.issubset(report.get('heads',[])):
        candidate = reviewed(rows[0],practice,signals[0],reviewed_rules())
    # Exploratory robust outlier flag, never a fault label. Suppress zero MAD.
    unusual = []
    durations = metrics.get('duration_s',[])
    if len(durations)>=5:
        center = median(durations)
        mad = median(abs(t-center) for t in durations)
        if mad>0:
            unusual = [index for index,t in zip(practice.indices,durations)
                       if abs(t-center)>3*1.4826*mad]
    return dict(unusual_duration=unusual,view=report['view'],count=len(rows),stats=stats,comparisons=comparisons,
                reference=candidate,source=report.get('recording'),
                practice=None if practice.limited or candidate else lesson)
