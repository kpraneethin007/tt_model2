"""Candidate timing and projected biomechanics, independent of ball detections."""
import numpy as np
from .pose_metrics import angle
from .shot_models import features,predict


def frame_features(poses,rackets,ball,audio,side):
    points=[]
    for p in sorted((p for p in poses if p.player==side),key=lambda p:p.t):
        if points and p.t<=points[-1]['t']:
            continue
        k=np.asarray(p.keypoints,float)
        good=(p.scores>=.5)&np.isfinite(k).all(axis=1)
        if not good[[5,6,11,12]].all():
            continue
        hip=k[[11,12]].mean(0)
        scale=float(np.linalg.norm(k[[5,6]].mean(0)-hip))
        if scale<10:
            continue
        def norm(x):
            return ((np.asarray(x)-hip)/scale).tolist()
        joints=[norm(q) if ok else None for q,ok in zip(k,good)]
        rackets_here={arm:rackets.get((side,p.frame,arm)) for arm in ('left','right')}
        valid=[a for a,r in rackets_here.items() if r and 'center' in r]
        arm=valid[0] if len(valid)==1 else None
        racket=rackets_here.get(arm)
        near_ball=ball.get(p.frame)
        observed=near_ball and not near_ball.get('interpolated')
        event=min(audio or [],key=lambda a:abs(a['t']-p.t),default=None)
        sound=[event['flux'],event['centroid_hz']/8000] if event and abs(event['t']-p.t)<=.05 else None
        points.append(dict(t=float(p.t),frame=int(p.frame),joints=joints,scale_px=scale,
            racket_arm=arm,racket=racket,racket_points=[norm(racket[name]) if racket else None
            for name in ('center','tip','handle')],audio=sound,
            ball=norm([near_ball['x'],near_ball['y']]) if observed else None))
    return points


def speed(a,b,arm):
    dt=b['t']-a['t']
    if not 0<dt<=.18:
        return None
    s,w=(5,9) if arm=='left' else (6,10)
    def offset(f):
        pt=f['joints'][w]
        return None if pt is None else np.subtract(pt,f['joints'][s])
    u,v=offset(a),offset(b)
    values=[]
    if u is not None and v is not None:
        values.append(np.linalg.norm(v-u)/dt)
    if a['racket_arm']==b['racket_arm']==arm:
        values.append(np.linalg.norm(np.subtract(b['racket_points'][0],a['racket_points'][0]))/dt)
    return float(max(values)) if values else None


def segment(frames,player):
    candidates=[]
    for arm in ('left','right'):
        rates=[None]+[speed(a,b,arm) for a,b in zip(frames,frames[1:])]
        for i in range(1,len(frames)-1):
            v=rates[i]
            if v is None or v<1.2 or not (v>(rates[i-1] or 0) and v>=(rates[i+1] or 0)):
                continue
            if max(rates[i-1] or 0,rates[i+1] or 0)<.8:
                continue
            left=right=i
            while left>1 and (rates[left-1] or 0)>.65 and frames[i]['t']-frames[left-1]['t']<.5:
                left-=1
            while right<len(frames)-1 and (rates[right+1] or 0)>.65 and frames[right+1]['t']-frames[i]['t']<.5:
                right+=1
            candidates.append(dict(t=frames[i]['t'],player=player,arm=arm,peak_speed=v,
                start=frames[left-1]['t'],end=frames[right]['t']))
    keep=[]
    for row in sorted(candidates,key=lambda c:-c['peak_speed']):
        if all(abs(c['t']-row['t'])>=.35 for c in keep):
            keep.append(row)
    # Multiple peaks in one continuous swing are not independent shots.
    grouped=[]
    for c in sorted(keep,key=lambda row:row['start']):
        if grouped and grouped[-1]['arm']==c['arm'] and c['start']<grouped[-1]['end']:
            last=grouped.pop()
            strongest=max((last,c),key=lambda q:q['peak_speed'])
            grouped.append(dict(strongest,start=last['start'],end=max(c['end'],last['end'])))
        else:
            grouped.append(c)
    return sorted(grouped,key=lambda c:c['t'])


def biomechanics(frames,peak,events):
    arm=peak['arm']
    t=peak['t']
    start,end=peak['start'],peak['end']
    s,e,w=(5,7,9) if arm=='left' else (6,8,10)
    window=[f for f in frames if start<=f['t']<=end]
    coverage=sum(f['joints'][w] is not None for f in window)/max(1,len(window))
    values={'elbow_deg':[],'stance_torso':[],'left_knee_deg':[],'right_knee_deg':[]}
    values.update(shoulder_deg=[],trunk_lean_deg=[],wrist_height_torso=[],racket_reach_torso=[])
    for f in window:
        j=f['joints']
        for name,ids in [('elbow_deg',(s,e,w)),('shoulder_deg',(s+6,s,e)),('left_knee_deg',(11,13,15)),('right_knee_deg',(12,14,16))]:
            if all(j[k] is not None for k in ids):
                a=angle(*[np.array(j[k]) for k in ids])
                if a is not None:
                    values[name].append(a)
        if j[5] and j[6] and j[11] and j[12]:
            axis=np.mean([j[5],j[6]],axis=0)-np.mean([j[11],j[12]],axis=0)
            if np.linalg.norm(axis)>.01:
                values['trunk_lean_deg'].append(float(np.degrees(np.arctan2(abs(axis[0]),-axis[1]))))
        if j[w]:
            values['wrist_height_torso'].append(-j[w][1])
            if f.get('racket_arm')==arm and f.get('racket_points',[None])[0]:
                values['racket_reach_torso'].append(float(np.linalg.norm(np.subtract(f['racket_points'][0],j[w]))))
        if j[15] and j[16]:
            values['stance_torso'].append(float(np.linalg.norm(np.subtract(j[15],j[16]))))
    metrics={name:dict(min=round(min(v),2),max=round(max(v),2),samples=len(v))
             for name,v in values.items() if len(v)>=3 and len(v)>=.75*len(window)}
    possible=[a['t'] for a in events if a['label']=='possible_racket' and
              a['player']==peak['player'] and abs(a['t']-t)<.1]
    contact=possible[0] if len(possible)==1 else None
    before=[f for f in frames if start-.4<=f['t']<start and f['joints'][w]]
    after=[f for f in frames if end<f['t']<=end+.5 and f['joints'][w]]
    recovery=None
    if len(before)>=2 and after:
        ready=np.median([f['joints'][w] for f in before],axis=0)
        prev=end
        for f in after:
            if f['t']-prev>.18:
                break
            if np.linalg.norm(f['joints'][w]-ready)<.35:
                recovery=f['t']
                break
            prev=f['t']
    # Screen for a projected reversal relative to the direction into peak speed.
    reversal=None
    pre=[f for f in window if f['t']<=t]
    if len(pre)>=3 and all(f['joints'][w] for f in pre):
        deltas=np.diff([f['joints'][w] for f in pre],axis=0)
        for k in range(len(deltas)-1):
            if np.dot(deltas[k],deltas[-1])<0:
                reversal=pre[k+1]['t']
    return dict(metrics=metrics,preparation_s=round(start-before[0]['t'],3) if reversal and len(before)>=2 else None,
        wrist_coverage=round(coverage,3),
        phases=dict(preparation=before[0]['t'] if len(before)>=2 else None,
                    backswing=start if reversal else None,forward_swing=reversal,
                    potential_contact=contact,follow_through=end if contact and end>contact else None,
                    recovery=recovery),duration_s=round(end-start,3),
        recovery_s=round(recovery-end,3) if recovery is not None else None)


def describe(frames,peak,events,model=None,heads=()):
    x=features(frames,peak['t'])
    return dict(**peak,**biomechanics(frames,peak,events),**predict(model,x,heads),
                masks=dict(pose=int(x[:,-1].sum()),racket=int(x[:,53].sum()),
                           ball=int(x[:,62].sum()),audio=int(x[:,65].sum())))
