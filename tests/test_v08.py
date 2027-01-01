import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from app import contact,technique
from app.coach_ai import answer,compare_reference,knowledge
from app.intelligence import blur_observations,load_models
from app.main import app
from app.racket import decode,update
from app.shot_intelligence import validate_manifest
from app.shot_models import StrokeNet,features,spin_target,spin_labels,predict
from scripts.train_shots import classification,contact_metrics


def row():
    return dict(player='near',player_id='p',session='s',split='train',video='a',permission='owner',
                start_s=0,end_s=1,hand='unknown',stroke='non_stroke',spin=['unknown'],spin_evidence='unknown')


def test_player_leakage():
    a=row()
    with pytest.raises(ValueError,match='player_id'):
        validate_manifest([a,dict(a,session='s2',video='b',split='test')])


def test_verified_spin_only():
    assert spin_target(row()) is None
    r=dict(row(),stroke='push',spin=['backspin','sidespin_left'],spin_evidence='instrumented')
    validate_manifest([r])
    assert sum(spin_target(r))==3
    assert spin_labels([1,1,0,0,0,0],.8)==['unknown']
    assert spin_labels([1,0,1,0,0,0],.8)==['topspin','sidespin_left','mixed']


@pytest.mark.parametrize('architecture',['tcn','transformer'])
def test_masked_models(architecture):
    model=StrokeNet(architecture).eval()
    x=features([],1)
    assert all(torch.isfinite(y).all() for y in model(torch.tensor(x[None])))
    assert predict(model,x,['hand','stroke','spin'])['stroke']=='unknown'


def test_motion_without_ball_or_racket():
    poses=[]
    for i in range(15):
        k=np.ones((17,2))*100
        k[11:13,1]+=100
        k[10,0]+=max(0,100-abs(i-7)**2*10)
        poses.append(SimpleNamespace(t=i/10,frame=i,keypoints=k,scores=np.ones(17),player='near'))
    f=technique.frame_features(poses,{},{},None,'near')
    peak=technique.segment(f,'near')[0]
    shot=technique.describe(f,peak,[])
    assert shot['masks']['racket']==shot['masks']['ball']==shot['masks']['audio']==0
    assert shot['phases']['potential_contact'] is None
    assert shot['spin']==['unknown'] and shot['stroke']=='unknown'
    assert technique.speed(f[0],f[4],'right') is None


def test_audio_interference():
    x=np.zeros(16000)
    x[8000:8032]=1
    events=contact.transients(x)
    assert len(events)==1 and abs(events[0]['t']-.5)<.02
    p=dict(t=.5,player='near')
    assert contact.attribute(events,[p],[],[])[0]['label']=='possible_racket'
    assert contact.attribute(events,[p,p],[],[])[0]['label']=='unassigned'
    assert contact.attribute(events,[],[],[])[0]['label']=='unassigned'
    assert contact.attribute(events,[],[dict(t=.5)],[.5])[0]['label']=='possible_bounce'
    assert not contact.transients(np.zeros(16000))


def test_racket_and_gaps():
    h=np.zeros((4,64,64))
    assert 'center' not in decode(h,[0,0],64)
    h[0,32,42]=h[1,32,50]=h[2,32,32]=1
    p=decode(h,[50,40],64)
    track={}
    assert update(track,1,0,np.array([50,40]),64,p)['axis_deg']==0
    assert update(track,1,.1,np.array([50,40]),64,p)['velocity_px_s']==[0,0]
    assert update(track,1,.5,np.array([50,40]),64,p)['velocity_px_s'] is None


def test_coach_limits_and_reference():
    s=dict(player='near',hand='unknown',stroke='unknown',metrics={},arm='right',t=.1,wrist_coverage=.9)
    assert 'cannot attribute' in answer(dict(shots=[s]),'why is my forehand inconsistent','near')['message']
    assert compare_reference(s,[]) is None
    s.update(view='side',stroke='loop',hand='forehand',metrics=dict(elbow_deg=dict(min=50,max=70,samples=5)))
    ref=dict(review_id='fixture',source='fixture',coach='fixture',reference_animation='fixture',
        hand='forehand',stroke='loop',view='side',metric='elbow_deg',range=[10,15],
        direction='above',approval='pending',drill='test',why='test',correction='test')
    assert compare_reference(s,[ref]) is None
    assert compare_reference(s,[dict(ref,approval='approved')])['observed_range']==20
    assert compare_reference(s,[dict(ref,approval='approved',view='front')]) is None


def test_knowledge_api():
    c=TestClient(app)
    assert c.get('/api/coach/library').json()==knowledge()
    assert all(k['approval']=='pending' for k in knowledge())
    assert c.post('/api/coach/invalid',json={'question':'why','player':'near'}).status_code==404


def test_evaluation():
    m=classification(['one','two'],[0,1],np.array([[.9,.1],[.5,.5]]))
    assert m['coverage']==.5 and m['supported_macro_f1']==.5
    assert m['matrix']==[[1,0,0],[0,0,1]]
    assert contact_metrics([1,1.01],[1])['extra']==1


def test_blur_mask():
    assert blur_observations([dict(frame=2,point=dict(interpolated=True))],30)==[]


def test_pilot_block(tmp_path,monkeypatch):
    import hashlib
    monkeypatch.setenv('RALLYSENSE_SHOT_MODELS',str(tmp_path))
    f=tmp_path/'stroke.pt'
    torch.save(dict(scope='pilot'),f)
    spec=dict(validation_id='test',sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (tmp_path/'approved.json').write_text(json.dumps(dict(stroke=spec)))
    with pytest.raises(ValueError,match='Pilot'):
        load_models()


def test_merged_motion_peaks():
    frames=[]
    for i,x in enumerate([0,.2,.65,.8,.9,1.03,1.45,1.65,1.7]):
        joints=[[0,0] for _ in range(17)]
        joints[10]=[x,0]
        frames.append(dict(t=i/10,joints=joints,racket_arm=None))
    assert len(technique.segment(frames,'near'))==1


def test_unknown_view_cannot_trigger_correction():
    assert compare_reference(dict(stroke='loop',hand='forehand',view='unknown'),[]) is None


def test_source_hash_cannot_cross_groups():
    first=dict(row(),sha256='digest')
    with pytest.raises(ValueError,match='sha256'):
        validate_manifest([first,dict(first,session='b',video='b',player_id='other',split='val')])


def test_comparable_session_delta_and_missing_measurements():
    def report(seconds):
        shot=dict(player='near',t=2,arm='right',stroke='unknown',hand='unknown',
                  metrics={},wrist_coverage=.9,duration_s=.5,recovery_s=seconds)
        return dict(shots=[shot]*3)
    message=answer(report(.3),'How is my recovery?','near',prior=report(.5))['message']
    assert '-0.200 s' in message and 'cannot establish improvement' in message
    assert 'too few' in answer(report(None),'recovery','near')['message']


def test_reject_duplicate_features_across_splits(tmp_path):
    from scripts.train_shots import read
    f=dict(joints=[[0,0]]*17,racket_points=[None]*3,ball=None,audio=None)
    (tmp_path/'x.json').write_text(json.dumps([dict(f,t=i/10) for i in range(10)]))
    rows=[dict(row(),session=s,player_id=s,video=s,sha256=s,split=s,review='accepted',
               features='x.json',peak_s=.5) for s in ['train','val','test']]
    path=tmp_path/'manifest.json'
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError,match='Feature leakage'):
        read(path,False)
