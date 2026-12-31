"""Regression for WebM codec time base misreported as nominal FPS."""
import json
import pytest
from ttanalytics import video

def test_recover_video_timing(monkeypatch):
    meta={"frames":[{"best_effort_timestamp_time":str(i/30)} for i in range(60)],
          "format":{"duration":"23.067"}}
    monkeypatch.setattr(video.subprocess,"check_output",lambda *a,**k:json.dumps(meta).encode())
    fps,count=video.recover_timing("input.webm")
    assert fps==pytest.approx(30)
    assert count==692

def test_invalid_pts_not_guessed(monkeypatch):
    monkeypatch.setattr(video.subprocess,"check_output",lambda *a,**k:b'{"frames":[]}')
    with pytest.raises(ValueError,match="cannot recover"):
        video.recover_timing("input.webm")

def test_bad_fps_metadata_uses_consistent_time_and_sequential_seek(monkeypatch):
    class Capture:
        def __init__(self,*a): self.index=0
        def isOpened(self): return True
        def get(self,prop):
            return {video.cv2.CAP_PROP_FPS:30000, video.cv2.CAP_PROP_FRAME_COUNT:685170,
                    video.cv2.CAP_PROP_FRAME_WIDTH:1920,video.cv2.CAP_PROP_FRAME_HEIGHT:1080}[prop]
        def grab(self): self.index+=1;return True
        def read(self): self.index+=1;return True,self.index
        def set(self,*a): raise AssertionError("Anomalous seek must not rely on broken metadata")
        def release(self): pass
    monkeypatch.setattr(video.cv2,"VideoCapture",Capture)
    monkeypatch.setattr(video,"recover_timing",lambda p:(30.,692))
    info=video.probe("fixture.webm")
    assert info.fps==30 and info.frame_count==692
    frames=list(video.iter_frames("fixture.webm",start_s=1,max_s=.1))
    assert [f[0] for f in frames]==[30,31,32]
    assert frames[0][1:]==(1.,31)
