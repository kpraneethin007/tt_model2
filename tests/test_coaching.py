from types import SimpleNamespace
import json
import numpy as np
from app.coaching import coaching_report

def sample():
    xy=np.zeros((17,2)); xy[5]=[-1,-2]; xy[6]=[1,-2]; xy[11]=[-1,0]; xy[12]=[1,0]
    return SimpleNamespace(player="near",t=1.0,keypoints=xy,scores=np.ones(17))

def test_empty():
    assert coaching_report([])["players"]["near"]["frames"]==[]

def test_pose_without_ball():
    report=coaching_report([sample()])
    assert report["players"]["near"]["samples"]==1
    assert report["players"]["far"]["samples"]==0
    json.dumps(report,allow_nan=False)

def test_low_confidence():
    p=sample(); p.scores[5]=.1
    assert coaching_report([p])["players"]["near"]["samples"]==0

def test_missing_joint():
    p=sample(); p.keypoints[9]=np.nan
    assert coaching_report([p])["players"]["near"]["frames"][0]["joints"][9] is None
