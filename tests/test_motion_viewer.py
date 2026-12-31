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
for(const f of ['coaching.js','world_pose.js']){
 vm.runInContext(fs.readFileSync('app/static/'+f,'utf8'),ctx);
}
const get=s=>vm.runInContext(s,ctx);
assert.equal(get('coachingNearest([{t:0},{t:1}],.5)'),null);
assert.equal(get('coachingNearest([{t:0},{t:1}],.95).t'),1);
assert.equal(get('coachingNearest([],0)'),null);
assert.equal(get('validateWorldPose({schema:"rallysense-world-pose-v1",frames:[{t:0,joints:Array(17).fill([0,0,1])}]})'),true);
assert.equal(get('validateWorldPose({schema:"rallysense-world-pose-v1",frames:[{t:0,joints:Array(17).fill([0,0])}]})'),false);
assert.equal(get('validateWorldPose({schema:"rallysense-world-pose-v1",frames:[{t:0,joints:Array(17).fill(null)},{t:0,joints:Array(17).fill(null)}]})'),false);
assert.ok(Math.abs(get('projectWorldPoint([0,0,1],Math.PI/2,0)[0]')-1)<1e-10);
assert.equal(get('validateCoachingReference({dimension:"2D image plane",players:{near:{frames:[]},far:{frames:[]}}})'),true);
assert.equal(get('validateCoachingReference({dimension:"2D image plane",players:{near:{frames:[{t:0,joints:Array(17).fill([0,0,1])}]},far:{frames:[]}}})'),false);
"""
    subprocess.run(["node","-e",script],cwd=ROOT,check=True)
