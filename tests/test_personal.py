"""Software fixtures exercise the gates. No athlete or coach labels are implied."""
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app import personal
from app.main import app
from app.routes_coach import JOBS


def frames(start=0):
    rows = []
    for i in range(5):
        joints = [None]*17
        for k,x,y in [(5,-.25,-1),(6,.25,-1),(7,-.45,-.6),(8,.55,-.7),
                      (9,-.6,-.2),(10,.75,i*.1-.65),(11,-.2,0),(12,.2,0)]:
            joints[k]=[x,y]
        rows.append(dict(t=start+i/10,joints=joints))
    return rows


def report():
    return dict(view='side',heads=['stroke','hand'],recording='fixture',shots=[
        dict(start=i,end=i+.4,t=i+.2,player='near',stroke='drive',hand='forehand',
             view='side',arm='right',motion=frames(i),duration_s=.4,peak_speed=3,
             wrist_coverage=1,metrics={'elbow_deg':dict(min=60,max=95,samples=5)})
        for i in range(3)])


def selection(**kwargs):
    return dict(dict(indices=[0,1,2],arm='right',hand='forehand',level='beginner',
                     style='all-round',grip='shakehand',limited=False,stroke='drive',
                     feed='steady',confirmed=True),**kwargs)


def rule():
    return dict(arm='right',level='beginner',style='all-round',grip='shakehand',
                feed='steady',view='side',hand='forehand',stroke='drive',approval='approved',
                review_id='test',source='test',coach='test',reference_animation='test',
                drill='test',why='test',correction='test',metric='elbow_deg',
                direction='above',range=[10,20],max_distance=.1,rights='cleared',
                permission_id='test',frames=frames())


def test_dtw_and_shape_similarity():
    a = personal.window(frames(),'right')
    b = a @ np.array([[0,1],[-1,0]])*1.2+[2,1]
    assert personal.align(a,a)['distance']==0
    assert personal.align(a,b)['shape_residual'] < .1
    assert personal.align(a,np.repeat(a,2,axis=0))['distance']==0
    assert personal.align(a,np.repeat(a,3,axis=0)) is None
    assert personal.align(a,a*[-1,1])['shape_residual']>.1


@pytest.mark.parametrize('change',[
    dict(approval='pending'),dict(grip='other'),dict(feed='variable'),dict(level='advanced'),
    dict(rights='unclear'),dict(arm='left'),dict(view='rear'),dict(permission_id=''),
    dict(frames=[]),dict(max_distance=0),dict(range=[30,40]),dict(range=None)])
def test_reference_rejects_incompatible_rules(monkeypatch,change):
    monkeypatch.setattr(personal,'reviewed_rules',lambda:[dict(rule(),**change)])
    assert personal.practice_review(report(),personal.Practice(**selection()))['reference'] is None


def test_reference_requires_observed_stroke_and_context(monkeypatch,tmp_path):
    monkeypatch.setenv('RALLYSENSE_SHOT_MODELS',str(tmp_path))
    (tmp_path/'approved.json').write_text(json.dumps(dict(personal_references=[rule()])))
    p=personal.Practice(**selection())
    r=report()
    result=personal.practice_review(r,p)
    assert result['reference']['correction']['observed_range']==35
    assert len(result['comparisons'])==2 and result['stats']['duration_s']['sd']==0
    assert 'recovery_s' not in result['stats']
    safe=personal.practice_review(r,personal.Practice(**selection(limited=True)))
    assert safe['reference'] is None and safe['practice'] is None
    r['shots'][0]['stroke']='unknown'
    assert personal.practice_review(r,p)['reference'] is None
    r['shots'][0]['stroke']='drive'
    r['heads']=[]
    assert personal.practice_review(r,p)['reference'] is None


def test_api_uses_only_server_observations(monkeypatch):
    r=report()
    monkeypatch.setattr(JOBS,'status',lambda job:dict(result=dict(intelligence=r)))
    monkeypatch.delenv('RALLYSENSE_SHOT_MODELS',raising=False)
    client=TestClient(app)
    def post(**kwargs):
        return client.post('/api/coach/fixture/practice',json=selection(**kwargs))
    assert post().json()['reference'] is None
    for patch in [dict(indices=[1,1]),dict(indices=[-1]),dict(indices=[4]),
                  dict(confirmed=False),dict(frames=frames()),dict(arm='left')]:
        assert post(**patch).status_code==422
    for key,value in [('player','far'),('start',.2),('wrist_coverage',.2),('motion',[])]:
        before=r['shots'][1][key]
        r['shots'][1][key]=value
        assert post().status_code==422
        r['shots'][1][key]=before
    r['shots'][1]['motion'][2]['joints'][10]=None
    assert post().status_code==422
    r['view']='unknown'
    assert post(indices=[0]).status_code==422


def test_reference_3d_omits_unrelated_fields():
    data=rule()
    world=frames()
    for f in world:
        f['joints']=[q+[0] if q else None for q in f['joints']]
        f['private']='excluded'
    data['world']=dict(schema='rallysense-world-pose-v1',frames=world)
    assert 'private' not in personal.world_reference(data)['frames'][0]
    world[1]['t']=1
    assert personal.world_reference(data) is None


def test_practice_browser_history_and_privacy(monkeypatch):
    import shutil
    chromium=shutil.which('chromium')
    if not chromium:
        pytest.skip("Requires Chromium")
    playwright=pytest.importorskip('playwright.sync_api')
    monkeypatch.delenv('RALLYSENSE_SHOT_MODELS',raising=False)
    r=report()
    r['heads']=[]
    monkeypatch.setattr(JOBS,'status',lambda job:dict(result=dict(intelligence=r)))
    client=TestClient(app)
    requests=[]
    def respond(route):
        req=route.request
        path=req.url.split('practice.test')[-1]
        if req.method=='POST':
            requests.append(req.post_data_json)
            resp=client.post(path,json=req.post_data_json)
        else:
            resp=client.get(path)
        route.fulfill(status=resp.status_code,body=resp.content,content_type=resp.headers['content-type'])
    with playwright.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=chromium,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':380,'height':820})
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.route('**/*',respond)
        page.goto('http://practice.test/')
        page.set_default_timeout(5000)
        page.locator('nav a[href="#progress"]').click()
        page.get_by_label('Nickname').fill('private fixture')
        page.get_by_label('Equipment').fill('private equipment')
        page.get_by_role('button',name='Save profile').click()
        page.locator('#profileBox > details > summary').click()
        page.get_by_role('button',name='Log practice').click()
        assert page.get_by_text('1 practice logged',exact=False).is_visible()
        page.get_by_role('button',name='Undo last entry').click()
        assert page.get_by_text('0 practices logged',exact=False).is_visible()
        page.locator('nav a[href="#analysis"]').click()

        def review(date):
            page.evaluate("""r=>{
              document.getElementById('results').hidden=false;
              renderPracticeReport({job_id:'fixture',calibration:{mode:'manual'},intelligence:r});
            }""",r)
            page.get_by_label('Session date').fill(date)
            for box in page.locator('#practice input[type=checkbox]').all():
                box.check()
            page.get_by_role('button',name='Review repetitions').click()
            page.get_by_role('button',name='Play comparison').click()
            assert page.evaluate('document.body.scrollWidth <= innerWidth')
        review('2020-01-01')
        page.get_by_role('button',name='Save practice set').click()
        page.reload()
        review('2020-01-02')
        assert page.get_by_text('This recording is unavailable',exact=False).count()==1
        r['recording']='different'
        review('2020-01-03')
        assert 'Changes since 2020-01-01' in page.locator('#practice').inner_text()
        assert not errors
        assert len(requests)==3 and 'private' not in json.dumps(requests)
        assert 'joints' not in page.evaluate('JSON.stringify(localStorage)')
        page.locator('nav a[href="#progress"]').click()
        page.once('dialog',lambda dialog:dialog.accept())
        page.get_by_role('button',name='Delete profile and history').click()
        assert page.evaluate("localStorage.getItem('rallysense.practice.v1')")=='[]'
        browser.close()


def test_prepare_never_approves_athlete_observations():
    from scripts.prepare_reference import prepare
    packet=prepare(dict(intelligence=report()),0)
    assert packet['approval']==packet['rights']=='pending'
    assert packet['coach'] is packet['stroke'] is packet['range'] is None
    assert 'recording' not in packet


def test_duration_flag_requires_spread_and_enough_repetitions():
    r=report()
    r['heads']=[]
    r['shots']=[dict(r['shots'][0],start=i,end=i+t,duration_s=t)
                for i,t in enumerate([.41,.39,.38,.4,.9])]
    args=personal.Practice(**selection(indices=list(range(5))))
    assert personal.practice_review(r,args)['unusual_duration']==[4]
    for row in r['shots'][:4]:
        row['duration_s']=.4
    assert not personal.practice_review(r,args)['unusual_duration']
