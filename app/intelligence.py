"""Bounded worker integration for optional research models and observed motion."""
from bisect import bisect_left
import hashlib
import json
import os
from pathlib import Path
import time
from .coach_ai import summary
from .contact import extract,attribute
from .technique import describe,frame_features,segment


def load_models():
    directory=os.getenv('RALLYSENSE_SHOT_MODELS')
    if not directory:
        return None,None,[],[]
    import torch
    from .racket import RacketNet
    from .shot_models import StrokeNet
    root=Path(directory)
    config=json.loads((root/'approved.json').read_text())
    models={}
    heads=[]
    for key in ('racket','stroke'):
        spec=config.get(key)
        if not spec or not spec.get('validation_id'):
            continue
        path=root/(key+'.pt')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:
            raise ValueError('Model digest mismatch')
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['scope']!=('reviewed' if key=='racket' else 'evaluation'):
            raise ValueError('Pilot checkpoints are not eligible')
        if key=='racket':
            model=RacketNet()
        else:
            model=StrokeNet(state['architecture'])
            heads=[h for h in state['heads'] if h in spec.get('validated_heads',[])]
        model.load_state_dict(state['model'])
        models[key]=model.eval()
    return models.get('racket'),models.get('stroke'),heads,config.get('references',[])


def blur_observations(rows,fps):
    """PR #3 native-raster adapter. Caller must match source, court and camera space."""
    return [dict(frame=r['frame'],t=r['frame']/fps,x=r['point']['center'][0],y=r['point']['center'][1])
            for r in rows if r.get('point') and r['point'].get('interpolated') is False]


def analyze_motion(source,result,opts,trajectory,view='unknown'):
    start=time.perf_counter()
    from .racket import track_rackets
    racket,model,heads,_=load_models()
    # Stabilized pose coordinates cannot directly index a native image crop.
    tracked=track_rackets(racket,source,result.poses) if racket and not opts.stabilize else {}
    from .match_segments import windows
    # Use overlapping context for peaks at boundaries. Only the half-open
    # core interval owns a peak or contact, so adjacent windows cannot repeat it.
    poses=sorted(result.poses,key=lambda p:p.t)
    pose_times=[p.t for p in poses]
    ball_times=[r['t'] for r in trajectory]
    bounces=[b.t for r in result.rallies for b in r.bounces]
    shots,events=[],[]
    audio_states=set()
    end=opts.start_s+opts.max_s
    for start_s,length in windows(opts.start_s,opts.max_s,30 if opts.max_s>60 else 60):
        stop=start_s+length
        left=max(opts.start_s,start_s-2)
        right=min(end,stop+2)
        subset=poses[bisect_left(pose_times,left):bisect_left(pose_times,right)]
        observations=trajectory[bisect_left(ball_times,left):bisect_left(ball_times,right)]
        ball={r['frame']:r for r in observations if not r.get('interpolated')}
        audio=extract(source,left,right-left)
        audio_states.add(audio is not None)
        frames={}
        peaks=[]
        for side in ('near','far'):
            frames[side]=frame_features(subset,tracked,ball,audio,side)
            peaks+=segment(frames[side],side)
        contacts=attribute(audio,peaks,observations,[t for t in bounces if left<=t<right])
        events.extend(e for e in contacts if start_s<=e['t']<stop)
        for p in sorted(peaks,key=lambda q:q['t']):
            if not start_s<=p['t']<stop:
                continue
            player_frames=frames[p['player']]
            shot=describe(player_frames,p,contacts,model,heads)
            shot['view']=view
            # Reviewed corrections require player and conditions in the practice endpoint.
            shot['correction']=None
            shot['motion']=[dict(t=f['t'],joints=f['joints']) for f in player_frames
                            if p['start']<=f['t']<=p['end']]
            shots.append(shot)
    with open(source,'rb') as stream:
        recording=hashlib.file_digest(stream,'sha256').hexdigest()
    players={s:summary([a for a in shots if a['player']==s]) for s in ('near','far')}
    return dict(status='Experimental movement candidates. Timing and phases are hypotheses.',
                start=opts.start_s,view=view,recording=recording,shots=shots,contacts=events,players=players,
                audio='partial' if len(audio_states)>1 else 'available' if True in audio_states else 'unavailable',
                racket_status='disabled for stabilized coordinates' if racket and opts.stabilize else
                    'experimental' if racket else 'no validated checkpoint',
                rackets=[dict(player=s,frame=i,arm=a,**r) for (s,i,a),r in tracked.items()],
                heads=heads,processing_ms=round(1000*(time.perf_counter()-start),2))
