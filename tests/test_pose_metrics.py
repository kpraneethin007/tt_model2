import numpy as np
from app.pose_metrics import angle, summarize_poses

def test_right_angle():
    assert angle(np.array([1,0]),np.array([0,0]),np.array([0,1]))==90

def test_degenerate():
    assert angle(np.zeros(2),np.zeros(2),np.ones(2)) is None

def test_empty_pose():
    assert summarize_poses([])["near"]["samples"]==0
