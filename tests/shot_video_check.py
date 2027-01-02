"""Opt-in private CPU diagnostic. Supply a short, authorized one-player crop."""
from pathlib import Path
import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request


def check(video,out):
    from playwright.sync_api import sync_playwright
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    server=subprocess.Popen([sys.executable,'-m','uvicorn','app.main:app','--port',str(port)])
    url=f'http://127.0.0.1:{port}'
    try:
        for _ in range(150):
            try:
                urllib.request.urlopen(url+'/api/health').close()
                break
            except OSError:
                time.sleep(.2)
        with sync_playwright() as pw:
            b=pw.chromium.launch(executable_path='/usr/bin/chromium',args=['--no-sandbox'])
            page=b.new_page()
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(url)
            page.locator('#video').set_input_files(str(video))
            page.locator('[name=pose_only][value=true]').check()
            page.locator('[name=camera_view]').select_option('side')
            start=time.monotonic()
            page.locator('#run').click()
            page.wait_for_function("!document.querySelector('#results').hidden || document.querySelector('#status').textContent.includes('failed')",timeout=240000)
            print('status',page.locator('#status').inner_text(),flush=True)
            page.wait_for_selector('#shotPanel button',timeout=10000)
            assert page.locator("#results .ball:visible").count() == 0
            assert "Movements" in page.locator("#metrics").inner_text()
            assert page.locator("#metrics .metric").count() == 3
            elapsed=time.monotonic()-start
            job=page.locator('#job').inner_text().split()[-1]
            result=page.request.get(url+'/api/jobs/'+job).json()['result']
            report=result['intelligence']
            out.mkdir(parents=True,exist_ok=True)
            (out/'report.json').write_text(json.dumps(dict(elapsed=elapsed,result=result)))
            assert result['pose_only'] and not result['trajectory'] and report['shots']
            page.locator('#shotPanel button').nth(min(1,len(report['shots'])-1)).click()
            page.get_by_role('button',name='Replay this interval').click()
            page.wait_for_function("document.querySelector('#annotatedVideo').currentTime>0",timeout=10000)
            page.get_by_role('button',name='Ask CoachAI').click()
            page.wait_for_selector('#shotPanel [aria-live] p')
            print('answer',page.locator('#shotPanel [aria-live]').inner_text(),flush=True)
            preview=page.request.get(url+result['outputs']['preview'])
            assert preview.ok
            (out/'preview.mp4').write_bytes(preview.body())
            page.locator('#shotPanel').screenshot(path=str(out/'review.png'))
            print('verified',len(result['poses']),len(report['shots']),len(report['contacts']),elapsed)
            assert not errors,errors
            for question in ('Why is my forehand inconsistent?', 'Am I using my body correctly?',
                             'Why am I slow in recovery?', 'How can I improve my backhand?'):
                reply=page.request.post(url+'/api/coach/'+job,data=dict(player='near',question=question))
                assert reply.ok and 'pending' in reply.json()['status']
            if result.get('world'):
                page.locator('#openWorld').click()
                page.get_by_role('button',name='Next sample').click()
                page.get_by_role('button',name='Side',exact=True).click()
                assert 'Extracted actual' in page.locator('#worldPoseViewer').inner_text()
                page.locator('#worldPoseViewer').screenshot(path=str(out/'estimated.png'))
                print('estimated samples',len(result['world']['frames']))
            page.locator('nav a[href="#progress"]').click()
            page.get_by_label('Nickname').fill('Local test')
            page.get_by_role('button',name='Save profile').click()
            page.locator('#profileBox').screenshot(path=str(out/'profile.png'))
            page.locator('nav a[href="#analysis"]').click()
            page.locator('#practice').screenshot(path=str(out/'practice.png'))
            page.get_by_role('button',name='Review repetitions').click()
            assert 'Select a movement' in page.locator('#practice').inner_text()
            assert not errors, errors
            b.close()
    finally:
        server.terminate()
        server.wait(timeout=30)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('video',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    check(a.video,a.out)
