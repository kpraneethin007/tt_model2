import pytest
from scripts.validate_blur_manifest import validate
HEADER="session,video,frame,split,permission,state,width,height,x1,y1,x2,y2\n"
ROW="s1,a.mp4,0,train,consent-1,visible,1920,1080,50,60,70,65\n"
def test_visible(tmp_path):
    p=tmp_path/"m.csv";p.write_text(HEADER+ROW)
    assert validate(p)=={("train","visible"):1}
def test_leakage(tmp_path):
    p=tmp_path/"m.csv";p.write_text(HEADER+ROW+"s1,b.mp4,1,test,consent-1,absent,1920,1080,,,,\n")
    with pytest.raises(ValueError,match="leakage"):validate(p)
def test_out_of_bounds(tmp_path):
    p=tmp_path/"m.csv";p.write_text(HEADER+ROW.replace("70,65","2000,65"))
    with pytest.raises(ValueError,match="endpoints"):validate(p)
def test_unknown_not_negative(tmp_path):
    p=tmp_path/"m.csv";p.write_text(HEADER+"s1,a.mp4,0,train,consent-1,unknown,1920,1080,,,,\n")
    assert validate(p)=={("train","unknown"):1}
