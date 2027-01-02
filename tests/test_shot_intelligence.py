import pytest
from app.shot_intelligence import validate_shot, validate_manifest, coaching_evidence

def row(**kwargs):
    return dict(session="s1",video="a.mp4",player="near",permission="record-1",
                split="train",start_s=0,end_s=1,hand="forehand",stroke="loop",
                spin=["unknown"],spin_evidence="unknown",**kwargs)

def test_unknown_allowed():
    assert validate_shot(row())["spin"]==["unknown"]

def test_spin_hypothesis_not_truth():
    with pytest.raises(ValueError,match="ground truth"):
        validate_shot({**row(),"spin":["topspin"],"spin_evidence":"motion_hypothesis"})

def test_mixed_spin():
    validate_shot({**row(),"spin":["topspin","sidespin_left"],"spin_evidence":"controlled_drill"})

def test_session_leakage():
    with pytest.raises(ValueError,match="session leakage"):
        validate_manifest([row(),{**row(),"video":"b.mp4","split":"test"}])

def test_invalid_time():
    with pytest.raises(ValueError,match="interval"):
        validate_shot({**row(),"end_s":float("nan")})

def test_no_rpm_claim():
    assert coaching_evidence()["spin_rpm"] is None
