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

from app.coaching import smooth_frames, movement_candidates, observations

def motion_frame(t,x):
    joints=[None]*17
    joints[5]=[0.,0.]
    joints[9]=[x,0.]
    return {"t":t,"joints":joints,"angles":{}}

def test_motion_requires_contiguous_observations():
    frames=[motion_frame(0,0),motion_frame(.1,.3),motion_frame(.2,.6),motion_frame(1,2),motion_frame(1.1,2.3)]
    events=movement_candidates(frames)
    assert len(events)==1
    assert events[0]["arm"]=="left"
    assert events[0]["start_t"]==0
    assert events[0]["end_t"]==.2

def test_motion_rejects_missing_joint():
    frames=[motion_frame(0,0),motion_frame(.1,.3),motion_frame(.2,.6)]
    frames[1]["joints"][9]=None
    assert movement_candidates(frames)==[]

def test_smoothing_does_not_fill_missing_data():
    frames=[motion_frame(0,0),motion_frame(.1,4),motion_frame(.2,0)]
    assert smooth_frames(frames)[1]["joints"][9]==[0.,0.]
    frames[1]["joints"][9]=None
    assert smooth_frames(frames)[1]["joints"][9] is None

def test_smoothing_does_not_cross_gap():
    frames=[motion_frame(0,0),motion_frame(.5,4),motion_frame(.6,0)]
    assert smooth_frames(frames)[1]["joints"][9]==[4,0.]

def test_observations_require_coverage():
    frames=[{"angles":{"left_knee":100}} for _ in range(5)]
    assert observations(frames)["left_knee"]["median_deg"]==100
    assert observations(frames+[{"angles":{}}]*3)=={}

def test_duplicate_timestamp_not_exported():
    p=sample()
    assert coaching_report([p,p])["players"]["near"]["samples"]==1

from app.coaching import coaching_prompts

def test_review_prompts_abstain_when_no_evidence():
    assert coaching_prompts({},[])==[]
    assert coaching_prompts({"left_elbow":{}},[])==[]

def test_review_prompts_link_to_measured_features():
    prompts=coaching_prompts({"left_knee":{}},[{}])
    assert [p["lesson"] for p in prompts]==["stance","arm"]
    assert prompts[0]["evidence_joints"]==["left_knee"]
