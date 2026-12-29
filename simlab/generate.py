"""Generate independent labelled sequences; output compatible with learned ball loader."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from .camera import Camera
from .physics import step

def generate(out,sequences=12,frames=60,fps=60,seed=7):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    items=[];labels={};metadata=[]
    corners=np.array([[-1.37,-.7625,.76],[-1.37,.7625,.76],[1.37,.7625,.76],[1.37,-.7625,.76]])
    for s in range(sequences):
        cam=Camera(float(rng.uniform(0,360)),float(rng.uniform(12,89)))
        poly=cam.project(corners).round().astype(np.int32)
        color=[(130,130,130),(130,65,35),(50,115,40),(45,45,45)][s%4]
        p=np.array([-1.6,float(rng.uniform(-.5,.5)),1.15])
        v=np.array([float(rng.uniform(4,25)),float(rng.uniform(-1,1)),float(rng.uniform(1,3))])
        idle=s%4==0
        paths=[]
        for f in range(frames):
            im=np.full((cam.h,cam.w,3),int(rng.integers(45,85)),np.uint8)
            cv2.fillConvexPoly(im,poly,color)
            cv2.polylines(im,[poly],True,(235,235,235),2)
            net=cam.project([[0,-.7625,.9125],[0,.7625,.9125]]).round().astype(int)
            cv2.line(im,tuple(net[0]),tuple(net[1]),(180,180,180),2)
            xy=cam.project(p)
            visible=not idle and p[2]>.05 and 0<=xy[0]<cam.w and 0<=xy[1]<cam.h
            if visible:
                prev=cam.project(p-v/fps*.4)
                cv2.line(im,tuple(prev.round().astype(int)),tuple(xy.round().astype(int)),(245,245,245),3,cv2.LINE_AA)
            # Distractors: small bright objects unrelated to the ball.
            for _ in range(3):
                x,y=rng.integers([0,0],[cam.w,cam.h])
                cv2.circle(im,(int(x),int(y)),2,(190,190,190),-1)
            name=f"s{s:04d}_f{f:04d}.jpg";cv2.imwrite(str(out/name),im);paths.append(name)
            if f>=2:
                key=f"{s}:{f}"
                items.append({"id":key,"frames":paths[-3:]})
                labels[key]={"visible":bool(visible),"x":float(xy[0]) if visible else None,"y":float(xy[1]) if visible else None}
                metadata.append({"id":key,"sequence":s,"fps":fps,"table_corners":poly.tolist(),"ball_xyz_m":p.tolist() if visible else None,"idle":idle})
            for _ in range(4):p,v=step(p,v,1/(fps*4))
    for name,data in [("manifest.json",{"items":items}),("labels.json",{"labels":labels}),("metadata.json",metadata)]:
        (out/name).write_text(json.dumps(data))
    return len(items)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True);parser.add_argument("--sequences",type=int,default=12);parser.add_argument("--frames",type=int,default=60);parser.add_argument("--fps",type=int,default=60);parser.add_argument("--seed",type=int,default=7)
    a=parser.parse_args();print(generate(a.out,a.sequences,a.frames,a.fps,a.seed))
