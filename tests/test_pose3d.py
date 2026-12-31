from types import SimpleNamespace
from app.pose3d import convert_world_landmarks, COCO_TO_MP

def points():
    return [SimpleNamespace(x=i/100,y=.2,z=.3,visibility=.9,presence=.9) for i in range(33)]

def test_model_xyz_preserved():
    a=points()
    assert convert_world_landmarks(a,a)[9]==[COCO_TO_MP[9]/100,.2,.3]

def test_missing_confidence_does_not_invent_depth():
    a=points(); b=points(); b[15].visibility=.1
    assert convert_world_landmarks(a,b)[9] is None

def test_invalid_core_rejected():
    a=points(); b=points(); a[11].z=float("nan")
    assert convert_world_landmarks(a,b) is None

def test_wrong_landmark_shape_rejected():
    assert convert_world_landmarks([],points()) is None
