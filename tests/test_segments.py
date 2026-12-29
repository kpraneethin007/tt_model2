from app.config import ROOT
from app.match_segments import windows

def test_windows():
    assert list(windows(5,65)) == [(5,30),(35,30),(65,5)]
