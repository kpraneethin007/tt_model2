"""Exercise clip playback, point labels and filters with a local test pattern."""
import base64
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlparse

import pytest


def test_point_clips(tmp_path):
    chromium = shutil.which('chromium')
    if not chromium or not shutil.which('ffmpeg'):
        pytest.skip('Requires Chromium and FFmpeg')
    playwright = pytest.importorskip('playwright.sync_api')
    static = Path(__file__).resolve().parents[1] / 'app' / 'static'
    subprocess.check_call([
        'ffmpeg','-loglevel','error','-f','lavfi','-i','color=s=160x90:d=14:r=10',
        '-c:v','libvpx','-threads','1','-f','webm',str(tmp_path/'pattern.webm')])
    media=(tmp_path/'pattern.webm').read_bytes()
    data = dict(calibration=dict(corners='0,0;0,100;200,100;200,0'),job_id='one', preview_start=30, diagnostics=dict(frames=140), rallies=[
        dict(index=1,start_t=30,end_t=30.3,shots_estimate=2),
        dict(index=2,start_t=32,end_t=40,shots_estimate=7),
        dict(index=3,start_t=43.3,end_t=44,shots_estimate=3)],
        intelligence=dict(recording='example',shots=[
            dict(start=32,end=33),dict(start=41,end=41.25),dict(start=41.3,end=41.4)]))

    def route(req):
        path=urlparse(req.request.url).path
        if path=='/api/health':
            req.fulfill(json={'status':'ok'})
        elif path.startswith('/static/') or path=='/':
            req.fulfill(path=static/(Path(path).name or 'index.html'))
        else:
            req.abort()

    with playwright.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=chromium,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':375,'height':840})
        page.set_default_timeout(6500)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.route('**/*',route)
        page.goto('http://clips.test/')
        page.evaluate("""url=>{
          results.hidden=false; annotatedVideo.hidden=false; annotatedVideo.src=url;
        }""",'data:video/webm;base64,'+base64.b64encode(media).decode())
        page.wait_for_function('annotatedVideo.readyState>=2')
        def render():
            page.evaluate('data=>renderClips(data)',data)
        render()
        panel=page.locator('#clipReview')
        rows=panel.locator('.clipList .clipBar')
        def click(name):
            panel.get_by_role('button',name=name,exact=True).first.click()
        assert rows.count()==3
        panel.get_by_label('Clip group').select_option('all')
        assert rows.count()==4
        assert '6.0 s' in rows.nth(1).inner_text()
        assert page.evaluate('document.body.scrollWidth<=innerWidth')
        totals=panel.locator('.clipTotals')
        assert 'No confirmed points' in totals.inner_text()
        assert rows.nth(2).get_by_role('button',name='Won',exact=True).count()==0
        click('Won')
        click('Won')
        assert 'Left (near) · 1 won / 0 lost' in totals.inner_text()
        assert 'Right (far) · 0 won / 1 lost' in totals.inner_text()
        click('No point')
        assert 'No confirmed points' in totals.inner_text()
        click('Clear')
        click('Won')
        rows.nth(1).get_by_text('Lost',exact=True).click()
        click('Favorite Rally 2 · ~7 shots')
        render()
        click('Lost 1')
        group=panel.get_by_label('Clip group')
        group.select_option('saved')
        assert rows.count()==1
        group.select_option('long')
        assert rows.count()==1
        click('Play group')
        page.wait_for_function('annotatedVideo.currentTime>=4.6 && !annotatedVideo.paused')
        click('Stop clips')
        group.select_option('short')
        click('All 2')
        click('Play group')
        page.wait_for_function('annotatedVideo.currentTime>12 && !annotatedVideo.paused')
        page.wait_for_function('annotatedVideo.paused')
        group.select_option('all')
        rows.first.locator('button').first.click()
        page.wait_for_function('annotatedVideo.currentTime<1.3 && annotatedVideo.paused')
        click('+ Clip here')
        assert rows.count()==1
        click('Won')
        assert 'Already scored' in panel.inner_text()
        click('Remove my clip')
        assert rows.count()==0
        data['intelligence']['recording']='other'
        render()
        click('Unreviewed 3')
        data['rallies'][1]['point']=dict(winner='far',status='estimated',reason='double_bounce')
        render()
        player=panel.get_by_label('Player end')
        assert 'No confirmed points' in totals.inner_text()
        click('Lost 0')
        assert rows.count()==0
        click('Estimates 1')
        assert 'Estimated · Lost' in rows.first.inner_text()
        player.select_option('far')
        assert 'Estimated · Won' in rows.first.inner_text()
        click('Unsure')
        click('Unreviewed 3')
        click('Reset estimate')
        click('Estimates 1')
        click('Lost')
        click('Lost 1')
        assert 'Reviewed · Lost' in rows.first.inner_text()
        player.select_option('near')
        click('Won 1')
        assert 'Reviewed · Won' in rows.first.inner_text()
        assert page.evaluate('document.body.scrollWidth<=innerWidth')
        data['rallies']=[]
        data['intelligence']['shots']=[]
        render()
        click('+ Clip here')
        assert rows.count()==1
        assert not errors
        browser.close()
