"""One-at-a-time material sensitivity; preserve baseline and report failed returns."""
from dataclasses import replace
from .contact import impact
from .ball import flight

def material_sweep(position,velocity,spin,racket_velocity,normal,equipment,parameter,values):
    if parameter not in ("restitution","friction"): raise ValueError("Unknown parameter")
    rows=[]
    for value in values:
        eq=replace(equipment,**{parameter:float(value)})
        v,w=impact(velocity,spin,racket_velocity,normal,eq)
        result=flight(position,v,w)
        rows.append({"value":float(value),"legal":result["legal"],"landing":result["landing"],"velocity":v.tolist(),"spin":w.tolist()})
    return rows
