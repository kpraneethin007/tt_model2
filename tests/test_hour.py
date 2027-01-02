"""Full-session boundaries and short-window motion integration."""
from types import SimpleNamespace as NS

import numpy as np
from fastapi.testclient import TestClient

from app import config, intelligence, match_segments
from app.main import app
from app.routes_jobs import JOBS
from ttanalytics.analyze import AnalysisOptions


def test_hour_request(monkeypatch):
    def accept(video, options):
        return {'duration':options['duration_s']}
    monkeypatch.setattr(JOBS,'submit',accept)
    client=TestClient(app)
    def submit(seconds):
        return client.post('/api/analyze',files={'video':('hour.mp4',b'video')},
                           data={'duration_s':seconds})
    assert submit(3600).json()['duration']==3600
    assert submit(3600.1).status_code==422
    assert submit(-1).status_code==422
    assert config.MAX_UPLOAD_BYTES == 4 * 1024**3


def test_ntsc_frame_boundaries(monkeypatch):
    fps=30000/1001
    start=1.4
    spans=[]
    def run(path, opts):
        first=round(opts.start_s*fps)
        n=round(opts.max_s*fps)
        spans.append((first,first+n))
        return NS(frames_processed=n,elapsed_s=0,poses=[],ball=[],homographies={})
    monkeypatch.setattr(match_segments,'analyze',run)
    opts=AnalysisOptions(corners='',pose_only=True,start_s=start,max_s=3600)
    result=match_segments.analyze_segments(None,opts,NS(duration_s=3700,fps=fps))
    assert result.frames_processed==round(fps*3600)
    assert spans[0][0]==round(start*fps)
    assert all(a[1]==b[0] for a,b in zip(spans,spans[1:]))


def test_hour_motion_once_at_boundary_and_in_last_minute(monkeypatch,tmp_path):
    path=tmp_path/'input.mp4'
    path.write_bytes(b'fixture')
    poses=[]
    windows=[]
    def audio(source,start,length):
        windows.append((start,length))
        return [dict(t=t,flux=1,centroid_hz=500) for t in [35,3595] if start<=t<start+length]
    monkeypatch.setattr(intelligence,'extract',audio)
    monkeypatch.setattr(intelligence,'load_models',lambda:(None,None,[],[]))
    for t in (35,3595):
        for i in range(15):
            xy=np.full((17,2),100.)
            xy[11:13,1]+=100
            xy[10,0]+=max(0,100-abs(i-7)**2*10)
            frame=t*10+i-7
            poses.append(NS(t=frame/10,frame=frame,keypoints=xy,scores=np.ones(17),player='near'))
    report=intelligence.analyze_motion(path,NS(poses=poses,rallies=[]),
            NS(start_s=5,max_s=3600,stabilize=False),[])
    assert len(windows)==120 and max(n for _,n in windows)<=34
    assert [e['t'] for e in report['contacts']]==[35,3595]
    assert [round(s['t']) for s in report['shots']]==[35,3595]
    assert report['players']['near']['candidates']==2
