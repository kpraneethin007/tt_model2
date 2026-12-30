"""Bounded experimental simulation; inputs are hypothetical, not video measurements."""
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from simlab.engine.ball import flight
from simlab.engine.contact import impact
from simlab.engine.equipment import Equipment
router=APIRouter()
class Shot(BaseModel):
    incoming_speed: float=Field(5,ge=0,le=20)
    racket_speed: float=Field(5,ge=0,le=20)
    lift: float=Field(3,ge=0,le=12)
    tilt: float=Field(10,ge=-45,le=45)
    restitution: float=Field(.75,ge=0,le=1)
    friction: float=Field(.5,ge=0,le=1.5)
    spin_rpm: float=Field(0,ge=-6000,le=6000)
@router.post("/api/simlab/shot")
def simulate(s:Shot):
    a=np.radians(s.tilt)
    try:
        v,w=impact([-s.incoming_speed,0,0],[0,s.spin_rpm*2*np.pi/60,0],[s.racket_speed,0,s.lift],[np.cos(a),0,np.sin(a)],Equipment(s.restitution,s.friction))
    except ValueError as e:
        raise HTTPException(422,str(e))
    r=flight([-1.5,0,1.1],v,w)
    return {"path":r["path"][::5]+[r["path"][-1]],"landing":r["landing"],"legal":r["legal"],"speed_kmh":float(np.linalg.norm(v)*3.6),"spin_rpm":float(w[1]*60/(2*np.pi)),"experimental":True}
