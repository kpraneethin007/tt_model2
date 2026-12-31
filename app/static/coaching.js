/* Honest image-plane replay; no inferred depth or invented corrected motion. */
function renderCoaching(data){
 const root=document.getElementById("coachingReplay"), info=document.getElementById("coachingInfo");
 if(!root||!info)return;
 root.replaceChildren();
 info.textContent="Experimental 2D pose replay, independent of ball visibility. No validated 3D reconstruction or coach-approved correction yet.";
 if(!data){info.textContent+=" No coaching data for this analysis.";return;}
 const edges=[[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16],[0,5],[0,6]];
 for(const [side,p] of Object.entries(data.players)){
  const h=document.createElement("h4");h.textContent=side+" table end (not persistent identity)";root.append(h);
  if(!p.frames.length){const msg=document.createElement("p");msg.textContent=p.status;root.append(msg);continue;}
  const c=document.createElement("canvas");c.width=480;c.height=400;c.style.width="100%";c.style.maxWidth="480px";
  const slider=document.createElement("input");slider.type="range";slider.min=0;slider.max=p.frames.length-1;slider.value=0;slider.setAttribute("aria-label",side+" pose frame");
  const label=document.createElement("p");const ctx=c.getContext("2d");
  function draw(){const f=p.frames[Number(slider.value)];ctx.fillStyle="#101827";ctx.fillRect(0,0,c.width,c.height);
   const pt=q=>[240+q[0]*65,210+q[1]*65];
   ctx.strokeStyle="#8ab3ff";ctx.lineWidth=7;ctx.lineCap="round";
   for(const [a,b] of edges){if(!f.joints[a]||!f.joints[b])continue;ctx.beginPath();ctx.moveTo(...pt(f.joints[a]));ctx.lineTo(...pt(f.joints[b]));ctx.stroke();}
   ctx.fillStyle="#5de0ca";for(const q of f.joints){if(!q)continue;ctx.beginPath();ctx.arc(...pt(q),4,0,2*Math.PI);ctx.fill();}
   label.textContent=f.t.toFixed(2)+" s · "+Object.entries(f.angles).map(([k,v])=>k.replaceAll("_"," ")+": "+v+"° (2D)").join(" · ");
  }
  slider.addEventListener("input",draw);root.append(c,slider,label);draw();
 }
 const title=document.createElement("h4");title.textContent="General practice suggestions (not detected faults)";root.append(title);
 for(const lesson of Object.values(data.lessons)){const p=document.createElement("p");p.textContent=lesson.title+": "+lesson.drill+" (coach review pending)";root.append(p);}
}
