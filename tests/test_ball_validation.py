from app.config import ROOT
from ttanalytics.ball import BallObservation
from ttanalytics.ball_validation import LiveEvidence, confirmed_tracklets

def obs(i,x): return BallObservation(i,i/30,x,20,.9)
def test_idle_rejected():
    assert confirmed_tracklets([[obs(i,10) for i in range(8)]])==[]
def test_motion_confirmed():
    assert len(confirmed_tracklets([[obs(i,i*10) for i in range(8)]]))==1
def test_live_loss():
    e=LiveEvidence()
    assert not e.update([obs(0,10)],640)
    assert not e.update([obs(1,20)],640)
    assert e.update([obs(2,30)],640)
    assert not e.update([],640)
