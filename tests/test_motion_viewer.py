from pathlib import Path
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.skipif(shutil.which("node") is None,reason="Node.js unavailable")
def test_browser_motion_helpers():
    script=r"""
const vm=require('node:vm'), fs=require('node:fs'), assert=require('node:assert/strict');
const ctx=vm.createContext({});
for(const f of ['coaching.js','world_pose.js','world_pose_extract.js']){
 vm.runInContext(fs.readFileSync('app/static/'+f,'utf8'),ctx);
}
const get=s=>vm.runInContext(s,ctx);
assert.equal(get('coachingNearest([{t:0},{t:1}],.5)'),null);
assert.equal(get('coachingNearest([{t:0},{t:1}],.95).t'),1);
assert.equal(get('coachingNearest([],0)'),null);
assert.equal(get('convertBrowserWorldPose({})'),null);
get('var l=Array.from({length:33},(_,i)=>({x:i/100,y:.1,z:.2,visibility:.9}));var prediction={landmarks:[l],worldLandmarks:[l]}');
assert.equal(get('convertBrowserWorldPose(prediction)[9][0]'),.15);
assert.equal(get('convertBrowserWorldPose({landmarks:[l,l],worldLandmarks:[l,l]})'),null);
get('l[15].visibility=.1');
assert.equal(get('convertBrowserWorldPose(prediction)[9]'),null);
get('l[11].visibility=.1');
assert.equal(get('convertBrowserWorldPose(prediction)'),null);
assert.equal(get('validateWorldPose(browserWorldReport([{t:0,joints:Array(17).fill([0,0,1])}]))'),true);
assert.equal(get('validateWorldPose({schema:"rallysense-world-pose-v1",frames:[{t:0,joints:Array(17).fill([0,0,1])}]})'),true);
assert.equal(get('validateWorldPose({schema:"rallysense-world-pose-v1",frames:[{t:0,joints:Array(17).fill([0,0])}]})'),false);
assert.equal(get('validateWorldPose({schema:"rallysense-world-pose-v1",frames:[{t:0,joints:Array(17).fill(null)},{t:0,joints:Array(17).fill(null)}]})'),false);
assert.ok(Math.abs(get('projectWorldPoint([0,0,1],Math.PI/2,0)[0]')-1)<1e-10);
get('var q=Array(17).fill(null);q[5]=[0,0,0];q[7]=[.4,0,0];q[9]=[.4,.3,0];var f={t:0,joints:q};var lens=worldLimbLengths(Array(5).fill(f));');
assert.ok(Math.abs(get('lens["5:7"]')-.4)<1e-10);
assert.equal(get('Object.keys(worldLimbLengths([f])).length'),0);
assert.ok(Math.abs(get('retargetWorldFrame(f,{"5:7":.2,"7:9":.5}).joints[9][0]')-.2)<1e-10);
assert.ok(Math.abs(get('retargetWorldFrame(f,{"5:7":.2,"7:9":.5}).joints[9][1]')-.5)<1e-10);
assert.equal(get('retargetWorldFrame(f,lens).joints[10]'),null);
assert.equal(get('f.joints[7][0]'),.4);
get('var solved=solveWorldChains(f,{"5:7":.35,"7:9":.25}).joints');
assert.ok(Math.abs(get('Math.hypot(...solved[7])')-.35)<1e-9);
assert.ok(Math.abs(get('Math.hypot(...solved[9].map((v,i)=>v-solved[7][i]))')-.25)<1e-9);
assert.equal(get('solved[9][0]'),.4);
assert.equal(get('solved[10]'),null);

assert.equal(get('validateCoachingReference({dimension:"2D image plane",players:{near:{frames:[]},far:{frames:[]}}})'),true);
assert.equal(get('validateCoachingReference({dimension:"2D image plane",players:{near:{frames:[{t:0,joints:Array(17).fill([0,0,1])}]},far:{frames:[]}}})'),false);
"""
    subprocess.run(["node","-e",script],cwd=ROOT,check=True)
