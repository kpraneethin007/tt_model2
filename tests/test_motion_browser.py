"""Exercise the real browser DOM/canvas, not model inference, when Chrome is available."""
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]
CHROME=next((p for name in ("google-chrome","chromium","chromium-browser") if (p:=shutil.which(name))),None)

@pytest.mark.skipif(CHROME is None,reason="Chromium browser unavailable")
def test_coaching_motion_viewers_in_browser(tmp_path):
    js="\n".join((ROOT/"app/static"/name).read_text() for name in ("coaching.js","athlete.js","world_pose.js"))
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
 const body=[ [0,-.64,-.1],null,null,null,null,[.16,-.46,0],[-.16,-.46,0],
   [.26,-.19,0],[-.24,-.25,0],null,[-.4,-.34,-.2],[.09,0,0],[-.09,0,0],
   [.13,.36,-.1],[-.14,.36,0],[.15,.71,0],[-.16,.7,0] ];
 const fixture={schema:"rallysense-world-pose-v1",frames:[{t:0,joints:body,avatar:{9:[.26,-.18,-.21]}}]};
 world.dispatchEvent(new Event('clear-comparison'));
 world.dispatchEvent(new CustomEvent("rallysense-world-pose",{detail:{target:"actual",report:fixture}}));
 const appearance=world.querySelector("select");
 const surface=world.querySelector("canvas");
 const key=()=>surface.toDataURL();
 const pearl=key();
 check(appearance.value==="Pearl mannequin","default body finish");
 appearance.selectedIndex=1;appearance.dispatchEvent(new Event("change"));
 const kit=key();
 check(pearl!==kit,"training kit must change the rendered surface");
 world.querySelector(".bodyOptions input").click();
 check(kit!==key() && body[9]===null,"display hints must be optional and isolated");
 const angle=world.querySelectorAll('input[type="range"]')[1];
 const before=key();angle.value=-75;angle.dispatchEvent(new Event('input'));
 check(key()!==before,"rotating the 3D body should change the image");
 appearance.selectedIndex=2;appearance.dispatchEvent(new Event("change"));
 check(world.textContent.includes("confidence-gated joints"),"skeleton view retained");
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
