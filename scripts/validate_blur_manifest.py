"""Validate original blur annotations before converting to upstream format."""
import csv, math
from pathlib import Path

FIELDS=("session","video","frame","split","permission","state","width","height","x1","y1","x2","y2")
def validate(path):
    sessions={}; seen=set(); counts={}
    with Path(path).open(newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Missing manifest columns")
        for i,r in enumerate(reader,2):
            try:
                session,video,split,state=(r[k].strip() for k in ("session","video","split","state"))
                if not session or not video or not r["permission"].strip(): raise ValueError("missing provenance")
                if split not in ("train","val","test"): raise ValueError("invalid split")
                if sessions.setdefault(session,split)!=split: raise ValueError("session split leakage")
                frame,w,h=(int(r[k]) for k in ("frame","width","height"))
                if frame<0 or min(w,h)<=0: raise ValueError("invalid frame or dimensions")
                key=(video,frame)
                if key in seen: raise ValueError("duplicate video frame")
                seen.add(key)
                if state=="visible":
                    x1,y1,x2,y2=(float(r[k]) for k in ("x1","y1","x2","y2"))
                    if not all(math.isfinite(v) for v in (x1,y1,x2,y2)) or not (0<=x1<w and 0<=x2<w and 0<=y1<h and 0<=y2<h):
                        raise ValueError("invalid endpoints")
                elif state in ("absent","occluded","unknown"):
                    if any(r[k].strip() for k in ("x1","y1","x2","y2")): raise ValueError("unexpected endpoints")
                else: raise ValueError("invalid visibility state")
                counts[(split,state)]=counts.get((split,state),0)+1
            except (ValueError,TypeError,AttributeError) as e:
                raise ValueError(f"line {i}: {e}") from e
    if not counts: raise ValueError("empty manifest")
    return counts

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("manifest");a=p.parse_args()
    for (split,state),n in sorted(validate(a.manifest).items()): print(split,state,n)
