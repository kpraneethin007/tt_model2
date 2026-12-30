from simlab.engine.dataset_schema import validate_trial

def test_missing_metadata():
    assert validate_trial({})

def test_tracking_metadata():
    assert not validate_trial(dict(trial_id="a",session_id="s",video_path="a.mp4",rights="consented commercial training",camera_view="side",fps=120))
