"""Versioned shot annotation contract; unknown is not a negative or a spin label."""
import math

HANDS = {"forehand", "backhand", "unknown"}
STROKES = {"drive", "loop", "smash", "push", "block", "flick", "serve", "chop", "lob", "unknown"}
SPINS = {"topspin", "backspin", "sidespin_left", "sidespin_right", "low_spin", "unknown"}
SPIN_EVIDENCE = {"controlled_drill", "instrumented", "coach_review", "motion_hypothesis", "unknown"}

def validate_shot(row):
    for key in ("session", "video", "player", "permission"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError("missing " + key)
    if row.get("split") not in {"train", "val", "test"}:
        raise ValueError("invalid split")
    a, b = float(row["start_s"]), float(row["end_s"])
    if not all(map(math.isfinite, (a,b))) or a < 0 or b <= a:
        raise ValueError("invalid interval")
    if row.get("hand") not in HANDS or row.get("stroke") not in STROKES:
        raise ValueError("invalid stroke label")
    spins = row.get("spin")
    if not isinstance(spins,list) or not spins or len(set(spins)) != len(spins) or not set(spins) <= SPINS:
        raise ValueError("invalid spin labels")
    if ("unknown" in spins or "low_spin" in spins) and len(spins) != 1:
        raise ValueError("incompatible spin labels")
    if {"topspin","backspin"} <= set(spins) or {"sidespin_left","sidespin_right"} <= set(spins):
        raise ValueError("opposite spin components")
    evidence = row.get("spin_evidence")
    if evidence not in SPIN_EVIDENCE:
        raise ValueError("invalid spin evidence")
    if evidence in {"unknown","motion_hypothesis"} and spins != ["unknown"]:
        raise ValueError("hypothesis is not spin ground truth")
    return row

def validate_manifest(rows):
    groups, videos = {}, {}
    for row in rows:
        validate_shot(row)
        if groups.setdefault(row["session"],row["split"]) != row["split"]:
            raise ValueError("session leakage")
        if videos.setdefault(row["video"],row["split"]) != row["split"]:
            raise ValueError("video leakage")
    return len(rows)

def coaching_evidence(stroke=None, spin=None, pose=None):
    """Do not silently promote a model hypothesis to a measured fact."""
    return {"stroke": stroke, "spin": spin, "pose": pose,
            "spin_rpm": None, "status": "experimental",
            "limitations": ["Spin cannot be measured from body pose alone.",
                            "No automatic fault diagnosis without validated evidence."]}
