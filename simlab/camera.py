"""Pinhole projection for arbitrary azimuth and elevation."""
import numpy as np
class Camera:
    def __init__(self,azimuth,elevation,width=640,height=360):
        a,e=np.radians([azimuth,elevation])
        self.center=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])*5+np.array([0,0,.76])
        forward=np.array([0,0,.76])-self.center
        forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
        up=np.cross(right,forward)
        self.rotation=np.stack([right,-up,forward])
        self.w,self.h=width,height
    def project(self,p):
        q=(np.asarray(p)-self.center)@self.rotation.T
        return q[...,:2]/q[...,2:3]*self.w*.9+np.array([self.w/2,self.h/2])
