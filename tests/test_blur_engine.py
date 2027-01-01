import csv
import hashlib
import cv2
import numpy as np
import pytest
import torch

from scripts.blur_data import RealCrops
from scripts.blur_infer import metrics
from scripts.blur_inventory import overlaps
from scripts.blur_model import build
from scripts.blur_track import fill, geometry, link
from scripts.blur_train import line_target, run, simulate
from scripts.validate_blur_manifest import FIELDS


def test_offline_architecture(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Attempted external initialization')
    monkeypatch.setattr(torch,'load',forbidden)
    model=build().eval()
    assert sum(p.numel() for p in model.parameters()) == 1488531
    x,y=simulate(np.random.default_rng(43))
    assert x.shape==(9,48,64) and y.shape==(3,48,64)
    with torch.no_grad():
        assert tuple(model(torch.from_numpy(x)[None])[0].shape)==(1,3,48,64)


def test_resume(tmp_path):
    run(tmp_path/'full',2,4)
    run(tmp_path/'split',1,4)
    run(tmp_path/'split',2,4,True)
    a,b=[torch.load(tmp_path/name/'weights.pt',weights_only=True)['model'] for name in ('full','split')]
    assert all(torch.equal(a[k],b[k]) for k in a)
    with pytest.raises(ValueError):
        run(tmp_path/'split',3,5,True)


def test_streak_and_track():
    g=geometry([[12,8],[4,8]])
    assert g['length']==8 and g['center']==[8,8] and g['angle']==0
    assert line_target((12,16),g['endpoints'])[8,4:13].min()==1
    points=[dict(**geometry([[i*12,10],[i*12+8,10]]),score=.95,interpolated=False)
            for i in range(7)]
    track=link([[p] for p in points],5,30)
    assert all(track)
    track[3]=None
    assert fill(track,5,30)[3]['interpolated']
    track[2]=None
    assert fill(track,5,30)[3] is None


def test_unknown_and_interpolation_excluded():
    point=dict(center=[5,4],interpolated=True)
    rows=[dict(frame=i,point=point) for i in range(4)]
    labels={0:dict(status='unknown'),1:dict(status='occluded'),
            2:dict(status='visible_blur',endpoints=[[0,4],[10,4]])}
    m=metrics(rows,labels)
    assert m['recall']==0 and m['visible']==1 and m['precision'] is None
    assert m['background_rejection'] is None


def test_offset_overlap():
    a=np.eye(9)
    assert overlaps({1:a,2:a[2:]})[0]['offset_seconds']==-2


def test_ledger_binding_and_supervision(tmp_path):
    ledger=tmp_path/'ledger.csv'
    manifest=tmp_path/'labels.csv'
    with ledger.open('w') as f:
        f.write('video,sha256,session_group,split,commercial_approval,permission_record\n')
        for i,s in enumerate(('train','val','test')):
            video=tmp_path/f'{s}.mp4'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30,(128,96))
            for j in range(5):
                writer.write(np.full((96,128,3),i*50+j,np.uint8))
            writer.release()
            digest=hashlib.sha256(video.read_bytes()).hexdigest()
            f.write(f'{s}.mp4,{digest},s{i},{s},approved,ref{i}\n')
    with manifest.open('w') as f:
        w=csv.writer(f)
        w.writerow([*FIELDS,'court','review'])
        for i,s in enumerate(('train','val','test')):
            w.writerow([f's{i}',s+'.mp4',2,s,f'ref{i}','visible',128,96,58,40,70,40,'A','accepted'])
        w.writerow(['s0','train.mp4',3,'train','ref0','unknown',128,96,'','','','','A','pending'])
    real=RealCrops(tmp_path,ledger,manifest)
    assert len(real.samples)==1
    x,y=real.sample(np.random.default_rng(3))
    assert x.shape==(9,48,64) and np.all(y[:2]==-1) and y[-1].max()==1
    manifest.write_text(manifest.read_text().replace('ref0','bad'))
    with pytest.raises(ValueError):
        RealCrops(tmp_path,ledger,manifest)


def test_pilot_label_scope_and_mask(tmp_path):
    video = tmp_path/'sample.mp4'
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30,(128,96))
    for _ in range(4):
        writer.write(np.zeros((96,128,3),np.uint8))
    writer.release()
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    ledger = tmp_path/'ledger.csv'
    ledger.write_text('video,sha256,session_group,split,commercial_approval,permission_record\n'
                      f'sample.mp4,{digest},one,train,approved,record\n')
    labels = tmp_path/'manifest.csv'
    labels.write_text(','.join(FIELDS)+',court,review\n'
                      'one,sample.mp4,2,train,record,visible,128,96,50,48,70,48,A,pilot_visual\n'
                      'one,sample.mp4,3,train,record,occluded,128,96,,,,,A,pending\n')
    with pytest.raises(ValueError, match='independent'):
        RealCrops(tmp_path,ledger,labels)
    data = RealCrops(tmp_path,ledger,labels,pilot=True)
    assert data.pilot and len(data.samples)==1
    labels.write_text(labels.read_text().replace('pilot_visual','pending'))
    with pytest.raises(ValueError,match='Review'):
        RealCrops(tmp_path,ledger,labels,pilot=True)


def test_short_false_lock_requires_two_sided_support():
    from scripts.blur_track import repair_jumps
    clean=[dict(center=[30*i,50],score=.7,interpolated=False) for i in range(10)]
    bad=clean.copy()
    bad[3:7]=[dict(center=[600+i*10,80],score=.9) for i in range(4)]
    proposals=[[a,b] for a,b in zip(clean,bad)]
    proposals[5]=[bad[5]]
    result=repair_jumps(bad,proposals,10,30)
    assert result[3]['center']==[90,50] and result[5] is None
    assert fill(result,10,30)[5]['interpolated']
    bad[8]=dict(center=[100,10],score=.9)
    assert repair_jumps(bad,proposals,10,30)==bad


def test_heatmap_ends_on_candidate_frame(monkeypatch):
    from scripts import blur_infer
    seen=[]
    class Capture:
        idx=0
        def grab(self):
            self.idx+=1
            return True
        def get(self,prop):
            return 30
        def read(self):
            self.idx+=1
            return True,self.idx-1
        def release(self):
            pass

    def crop(window,*args):
        seen.append(list(window))
        return np.zeros((9,48,64),np.float32)

    monkeypatch.setattr(cv2,'VideoCapture',lambda path:Capture())
    monkeypatch.setattr(blur_infer,'load',lambda path:lambda x:[torch.zeros(1,3,48,64)])
    monkeypatch.setattr(blur_infer,'refine',crop)
    monkeypatch.setattr(blur_infer,'link',lambda seq,*args:[None]*len(seq))
    for start in [1,13]:
        rows=[dict(frame=i,court='A',candidates=[dict(score=.6)]) for i in (start,start+1)]
        blur_infer.hybrid('clip',rows,'weights',12)
    assert seen==[[0,1,2],[11,12,13],[12,13,14]]


def test_skip_frames_rejects_invalid_offsets():
    from scripts.blur_track import skip_frames

    class Capture:
        def grab(self):
            return False

    skip_frames(Capture(), 0)
    with pytest.raises(ValueError, match='Negative'):
        skip_frames(Capture(), -1)
    with pytest.raises(ValueError, match='exceeds'):
        skip_frames(Capture(), 1)
