"""Exercise the real browser DOM/canvas, not model inference, when Chrome is available."""
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]
CHROME=next((p for name in ("google-chrome","chromium","chromium-browser") if (p:=shutil.which(name))),None)

@pytest.mark.skipif(CHROME is None,reason="Chromium browser unavailable")
def test_coaching_motion_viewers_in_browser(tmp_path):
    js="\n".join((ROOT/"app/static"/name).read_text() for name in ("coaching.js","world_pose.js"))
    checks=r"""
const check=(condition,message)=>{if(!condition)throw Error(message);};
try {
 const joints=Array.from({length:17},(_,i)=>[(i%2)*.4,(i%5)*.4]);
 const data={dimension:"2D image plane",selection_mode:"solo_uncalibrated",lessons:{},players:{
 near:{frames:[{t:2,joints,angles:{}},{t:3,joints,angles:{}}]},
 far:{frames:[]}}};
 renderCoaching(data);
 const root=document.querySelector("#coachingReplay"),slider=root.querySelector('input[type="range"]');
 check(Number(slider.min)===2&&Number(slider.max)===3,"continuous source timeline");
 check(root.querySelectorAll("canvas").length===2,"two replay canvases");
 slider.value=2.5;slider.dispatchEvent(new Event("input"));
 check(root.textContent.includes("gap not filled"),"occlusion must not display stale avatar");
 slider.value=3;slider.dispatchEvent(new Event("input"));
 check(root.textContent.includes("Sample 3.00 s"),"visible sample at end");
 const report={schema:"rallysense-world-pose-v1",frames:[{t:0,joints:joints.map(q=>[...q,.1])},{t:.1,joints:joints.map(q=>[...q,.2])}]};
 mountWorldPoseViewer();
 const world=document.querySelector("#worldPoseViewer");
 world.dispatchEvent(new CustomEvent("rallysense-world-pose",{detail:{target:"actual",report}}));
 world.dispatchEvent(new CustomEvent("rallysense-world-pose",{detail:{target:"reference",report}}));
 check(world.querySelectorAll("canvas").length===2,"3D comparison canvases");
 check(world.textContent.includes("Extracted reference loaded"),"reference event");
 const yaw=world.querySelectorAll('input[type="range"]')[1];
 yaw.value=45;yaw.dispatchEvent(new Event("input"));
 check(world.textContent.includes("not verified corrections"),"reference disclaimer");
 document.body.dataset.result="pass";
} catch(e) {document.body.dataset.result="fail";document.body.append(String(e));}
"""
    html='<html><body><p id="coachingInfo"></p><div id="coachingReplay"></div><div id="worldPoseViewer"></div><script>'+js+'\n'+checks+'</script></body></html>'
    path=tmp_path/"motion.html";path.write_text(html)
    run=subprocess.run([CHROME,"--headless","--no-sandbox","--disable-dev-shm-usage","--disable-gpu",
        "--user-data-dir="+str(tmp_path/"chrome"),"--dump-dom",path.as_uri()],
        capture_output=True,text=True,timeout=45)
    assert run.returncode==0,run.stderr[-2000:]
    assert 'data-result="pass"' in run.stdout,run.stdout[-2000:]
