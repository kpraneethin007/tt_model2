import cv2
import numpy as np
from app.table_detection import detect_frame

def test_grey_table():
    frame=np.zeros((480,640,3),np.uint8)
    p=np.array([[100,400],[540,400],[440,100],[200,100]],np.int32)
    cv2.fillConvexPoly(frame,p,(130,130,130))
    assert detect_frame(frame) is not None
