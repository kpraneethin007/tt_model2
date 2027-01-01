import pytest
from fastapi.testclient import TestClient

from scripts import blur_lab as lab


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, 'work', tmp_path, raising=False)
    monkeypatch.setattr(lab, 'jobs', {})
    with TestClient(lab.app, headers={'x-rally-lab': '1'}) as c:
        yield c


def test_private_lab_upload(client):
    assert 'BlurBall v5' in client.get('/').text
    assert client.post('/clips',headers={'x-rally-lab':'0'}).status_code==403
    path='/clips/'+client.post('/clips').json()['id']
    assert client.post(path+'/chunk?offset=1',content=b'x').status_code==409
    assert client.post(path+'/chunk?offset=0',content=b'bad').json()=={'received':3}
    assert client.get(path+'/input.mp4').status_code==404
    assert client.post(path+'/inspect').status_code==422
    assert client.delete(path).status_code==200
    assert client.get(path).status_code==404


def test_lab_bounds_and_busy_lock(client,monkeypatch):
    token=client.post('/clips').json()['id']
    path='/clips/'+token
    lab.jobs[token].update(width=640,height=360,count=180,fps=30,stage='Ready')
    settings=dict(roi=[0,0,641,300],start=0,frames=60,diameter=6)
    assert client.post(path+'/run',json=settings).status_code==422
    settings['roi']=[0,0,640,300]
    monkeypatch.setattr(lab.pool,'submit',lambda *args:None)
    assert client.post(path+'/run',json=settings).status_code==200
    assert client.post(path+'/run',json=settings).status_code==409
    assert client.delete(path).status_code==409
    assert client.get(path+'/blur.mp4').status_code==404
