"""Synthetic integration: technique mode must never invoke ball inference."""
from types import SimpleNamespace
import numpy as np
from app import config
import importlib

def test_pose_only_skips_ball_detector(monkeypatch):
    mod=importlib.import_module("ttanalytics.analyze")
    frame=np.zeros((100,100,3),dtype=np.uint8)
    monkeypatch.setattr(mod,"probe",lambda _: SimpleNamespace(fps=30,width=100,height=100))
    monkeypatch.setattr(mod,"iter_frames",lambda *args: iter((i,i/30,frame) for i in range(7)))
    def forbidden(*args,**kwargs):
        raise AssertionError("ball detector invoked")
    monkeypatch.setattr(mod,"ClassicalBallDetector",forbidden)
    monkeypatch.setattr(mod.pose_mod,"available",lambda: True)
    monkeypatch.setattr(mod,"cached_pose",lambda: SimpleNamespace(players=lambda idx,*args: [idx]))
    options=mod.AnalysisOptions(corners="10,80;90,80;70,20;30,20",stabilize=False,pose=True,pose_fps=10,pose_only=True)
    result=mod.analyze("synthetic",options)
    assert result.frames_processed==7
    assert result.poses==[0,3,6]
    assert result.ball==[] and result.rallies==[]
