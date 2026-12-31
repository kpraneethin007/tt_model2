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


def test_solo_rejects_multiple_and_low_confidence():
    from ttanalytics.pose import choose_single_player
    kp=np.zeros((17,2)); sc=np.ones(17)
    assert len(choose_single_player(0,0,[kp],[sc]))==1
    assert choose_single_player(0,0,[kp,kp],[sc,sc])==[]
    sc[5]=.1
    assert choose_single_player(0,0,[kp],[sc])==[]

def test_uncalibrated_solo_never_needs_ball_or_table(monkeypatch):
    mod=importlib.import_module("ttanalytics.analyze")
    frame=np.zeros((100,100,3),dtype=np.uint8)
    monkeypatch.setattr(mod,"probe",lambda _: SimpleNamespace(fps=30,width=100,height=100))
    monkeypatch.setattr(mod,"iter_frames",lambda *args: iter((i,i/30,frame) for i in range(7)))
    def forbidden(*args,**kwargs):
        raise AssertionError("ball or table or camera stabilization initialized")
    monkeypatch.setattr(mod,"ClassicalBallDetector",forbidden)
    monkeypatch.setattr(mod.TableCalibration,"from_string",forbidden)
    monkeypatch.setattr(mod,"CameraTracker",forbidden)
    monkeypatch.setattr(mod.pose_mod,"available",lambda: True)
    def players(idx,t,frame,cal,H):
        assert cal is None
        return [idx]
    monkeypatch.setattr(mod,"cached_pose",lambda: SimpleNamespace(players=players))
    result=mod.analyze("synthetic",mod.AnalysisOptions(corners="",pose=True,pose_only=True,pose_fps=10))
    assert result.poses==[0,3,6]
    assert result.ball==[] and result.rallies==[]


def test_solo_video_preview_end_to_end_with_mock_pose(tmp_path, monkeypatch):
    """Exercise actual codec and files, with synthetic frames and mocked pose inference."""
    import cv2, json
    from ttanalytics.pose import PlayerPose
    from ttanalytics.video import probe
    from app.match_segments import analyze_segments
    mod=importlib.import_module("ttanalytics.analyze")
    clip=tmp_path/"solo.mp4"
    writer=cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*"mp4v"),30,(128,128))
    assert writer.isOpened()
    for i in range(12):
        writer.write(np.full((128,128,3),i*5,dtype=np.uint8))
    writer.release()
    xy=np.zeros((17,2),dtype=np.float32)+64
    xy[[5,6]]=[[50,40],[78,40]]
    xy[[11,12]]=[[55,75],[73,75]]
    def players(idx,t,frame,cal,H):
        assert cal is None
        return [PlayerPose(idx,t,"near",xy,np.ones(17))]
    monkeypatch.setattr(mod.pose_mod,"available",lambda: True)
    monkeypatch.setattr(mod,"cached_pose",lambda: SimpleNamespace(players=players))
    opts=mod.AnalysisOptions(corners="",pose=True,pose_only=True,pose_fps=10,preview_video=True)
    result=analyze_segments(clip,opts,probe(clip))
    summary=mod.write_outputs(result,opts,tmp_path/"results")
    assert result.frames_processed==12 and len(result.poses)==4
    assert summary["pose"]["samples"]==4
    assert (tmp_path/"results"/"preview.mp4").stat().st_size>0
    assert len(json.loads((tmp_path/"results"/"poses.json").read_text()))==4
    assert json.loads((tmp_path/"results"/"rallies.json").read_text())==[]
