"""Offline reproducible return experiment; SI units and explicit model assumptions."""
import argparse,json
from pathlib import Path
from .equipment import Equipment
from .stroke_solver import solve

def run(spec):
    eq=Equipment(**spec.get("equipment",{}))
    candidates=solve(spec["position"],spec["velocity"],spec["spin"],spec["target"],eq,top_k=spec.get("top_k",5),trials=spec.get("trials",30),seed=spec.get("seed",7))
    return {"model":"experimental-v1","inputs":spec,"candidates":candidates,"limitations":["Uncalibrated equipment and aerodynamics","Racket-only optimization; human feasibility not established","Simulated legal fraction is not empirical success"]}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input");p.add_argument("--out",required=True)
    a=p.parse_args();result=run(json.loads(Path(a.input).read_text()))
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False))
