"""Bounded worker integration for optional research models and observed motion."""
import hashlib
import json
import os
from pathlib import Path
import time
from .coach_ai import compare_reference,summary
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
    if opts.max_s>60:
        return dict(status='Choose a clip of 60 seconds or less for shot analysis.',shots=[],
                    players={},contacts=[],rackets=[],start=opts.start_s)
    from .racket import track_rackets
    racket,model,heads,references=load_models()
    # Stabilized pose coordinates cannot directly index a native image crop.
    tracked=track_rackets(racket,source,result.poses) if racket and not opts.stabilize else {}
    audio=extract(source,opts.start_s,opts.max_s)
    ball={r['frame']:r for r in trajectory if not r.get('interpolated')}
    frames={}
    peaks=[]
    for side in ['near','far']:
        frames[side]=frame_features(result.poses,tracked,ball,audio,side)
        peaks+=segment(frames[side],side)
    events=attribute(audio,peaks,trajectory,[b.t for r in result.rallies for b in r.bounces])
    shots=[]
    for p in sorted(peaks,key=lambda q:q['t']):
        shot=describe(frames[p['player']],p,events,model,heads)
        shot['view']=view
        shot['correction']=compare_reference(shot,references)
        shots.append(shot)
    players={s:summary([a for a in shots if a['player']==s]) for s in frames}
    return dict(status='Experimental movement candidates. Timing and phases are hypotheses.',
                start=opts.start_s,view=view,shots=shots,contacts=events,players=players,
                audio='available' if audio is not None else 'unavailable',
                racket_status='disabled for stabilized coordinates' if racket and opts.stabilize else
                    'experimental' if racket else 'no validated checkpoint',
                rackets=[dict(player=s,frame=i,arm=a,**r) for (s,i,a),r in tracked.items()],
                heads=heads,processing_ms=round(1000*(time.perf_counter()-start),2))
