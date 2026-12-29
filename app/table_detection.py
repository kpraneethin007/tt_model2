"""Conservative colour/geometry table calibration for full-table views."""
import cv2
import numpy as np

def detect_frame(frame):
    h,w=frame.shape[:2]
    scale=min(1.,800/max(h,w))
    im=cv2.resize(frame,None,fx=scale,fy=scale) if scale<1 else frame
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    candidates=[]
    for mask in [cv2.inRange(hsv,(35,55,35),(95,255,255)), cv2.inRange(hsv,(95,55,35),(135,255,255)), cv2.inRange(hsv,(0,0,65),(180,45,205))]:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            hull=cv2.convexHull(c)
            area=cv2.contourArea(hull)
            if not .04*im.shape[0]*im.shape[1]<area<.75*im.shape[0]*im.shape[1]: continue
            for eps in (.015,.025,.035):
                q=cv2.approxPolyDP(hull,eps*cv2.arcLength(hull,True),True)
                if len(q)!=4 or not cv2.isContourConvex(q): continue
                p=q.reshape(4,2).astype(float)
                top,bottom=np.split(p[np.argsort(p[:,1])],2)
                top=top[np.argsort(top[:,0])]
                bottom=bottom[np.argsort(bottom[:,0])]
                ordered=np.array([bottom[0],bottom[1],top[1],top[0]])
                near=np.linalg.norm(bottom[1]-bottom[0]); far=np.linalg.norm(top[1]-top[0])
                if min(near,far)<30: continue
                if np.min(bottom[:,1])-np.max(top[:,1])<15: continue
                fill=cv2.contourArea(c)/max(area,1)
                if fill<.72: continue
                # Reject uniform backgrounds without a visible quadrilateral boundary.
                edge=cv2.Canny(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),40,100)
                border=np.zeros_like(edge)
                cv2.polylines(border,[ordered.astype(np.int32)],True,255,5)
                support=np.count_nonzero((cv2.dilate(edge,np.ones((5,5),np.uint8))>0)&(border>0))/max(1,np.count_nonzero(border))
                if support<.30: continue
                candidates.append((area*fill*support,ordered/scale))
                break
    if not candidates: return None
    return max(candidates,key=lambda x:x[0])[1]

def detect_video(path,start_s=0):
    cap=cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC,max(0,start_s)*1000)
        ok,frame=cap.read()
        if not ok: return None
        p=detect_frame(frame)
        if p is None: return None
        return ";".join(f"{round(x)},{round(y)}" for x,y in p)
    finally:
        cap.release()
