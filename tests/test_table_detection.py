import cv2
import numpy as np
from app.table_detection import detect_frame

def test_blue_table():
    frame=np.zeros((480,640,3),np.uint8)
    points=np.array([[100,400],[540,400],[440,100],[200,100]],np.int32)
    cv2.fillConvexPoly(frame,points,(180,70,20))
    got=detect_frame(frame)
    assert got is not None
    assert np.max(np.abs(got-points))<12

def test_no_table():
    assert detect_frame(np.zeros((480,640,3),np.uint8)) is None
