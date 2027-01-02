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


def test_display_estimates_are_isolated_and_finite():
    from app.pose3d import avatar_hints
    world, image=points(), points()
    image[15].visibility=.2
    world[31].z=float('inf')
    joints=convert_world_landmarks(world,image)
    hints=avatar_hints(world,joints)
    assert hints['9']==[.15,.2,.3]
    assert joints[9] is None
    assert 'leftToe' not in hints
    assert '10' not in hints


def test_inverted_body_is_rejected():
    from app.pose3d import upright
    assert not upright(None)
    j=[[0,0,0] for _ in range(17)]
    j[5][1]=j[6][1]=.3
    assert not upright(j)
    j[5][1]=j[6][1]=-.3
    assert upright(j)
