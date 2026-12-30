"""Seeded Monte Carlo evaluation of execution and equipment uncertainty."""
import numpy as np
from dataclasses import replace
from .contact import impact
from .ball import flight

def evaluate(position,velocity,spin,target,equipment,racket_velocity,normal,n=100,seed=7,speed_sigma=.3,angle_sigma=.02):
    if n<1: raise ValueError("n must be positive")
    rng=np.random.default_rng(seed)
    errors=[];legal=0
    for _ in range(n):
        eq=replace(equipment,restitution=float(np.clip(equipment.restitution+rng.normal(0,.03),0,1)),friction=max(0,equipment.friction+rng.normal(0,.05)))
        try:
            v,w=impact(velocity,spin,np.asarray(racket_velocity)+rng.normal(0,speed_sigma,3),np.asarray(normal)+rng.normal(0,angle_sigma,3),eq)
        except ValueError: continue
        result=flight(position,v,w)
        if result["legal"]:
            legal+=1
            errors.append(float(np.linalg.norm(np.asarray(result["landing"][:2])-target)))
    return {"trials":n,"legal_fraction":legal/n,"mean_target_error_m":float(np.mean(errors)) if errors else None}
