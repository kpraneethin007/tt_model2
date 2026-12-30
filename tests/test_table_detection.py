import cv2
import numpy as np
from app.table_detection import detect_frame

def test_blue_table():
    frame=np.zeros((480,640,3),np.uint8)
    points=np.array([[100,400],[540,400],[440,100],[200,100]],np.int32)
    cv2.fillConvexPoly(frame,points,(180,70,20))
    got=detect_frame(frame)
    assert got is not None
     # Detection tests localization; axis ordering has separate geometry tests.
    distances=np.linalg.norm(got[:,None,:]-points[None,:,:],axis=2)
    assert np.max(distances.min(axis=0))<12
    assert len(set(distances.argmin(axis=1)))==4

def test_no_table():
    assert detect_frame(np.zeros((480,640,3),np.uint8)) is None


def test_clipped_surface_rejected():
    frame=np.zeros((480,640,3),np.uint8)
    cv2.rectangle(frame,(0,120),(420,400),(180,70,20),-1)
    assert detect_frame(frame) is None
