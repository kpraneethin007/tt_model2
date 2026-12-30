"""Validate experimental metadata before using observations for model extraction."""
import math

def validate_trial(trial):
    errors=[]
    for key in ("trial_id","session_id","video_path","rights","camera_view"):
        if not isinstance(trial.get(key),str) or not trial[key].strip(): errors.append("Missing "+key)
    fps=trial.get("fps")
    if not isinstance(fps,(int,float)) or not math.isfinite(fps) or fps<=0: errors.append("Invalid fps")
    if trial.get("purpose")=="equipment_calibration":
        for key in ("equipment_id","ball_id"):
            if not trial.get(key): errors.append("Missing "+key)
        for key in ("incoming_normal_m_s","outgoing_normal_m_s"):
            value=trial.get(key)
            if not isinstance(value,(int,float)) or not math.isfinite(value) or value<0: errors.append("Invalid "+key)
    return errors
