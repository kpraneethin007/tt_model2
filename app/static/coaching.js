/* Image-plane replay only. A reference is another user-provided recording, not a prescribed correction. */
let coachingPlaybackTimers=[];
function validateCoachingReference(data){
 if(data?.dimension!=="2D image plane"||!data.players)return false;
 return ["near","far"].every(side=>{
  const frames=data.players[side]?.frames;
  return Array.isArray(frames)&&frames.length<=1800&&frames.every((f,i)=>
   Number.isFinite(f?.t)&&(!i||f.t>frames[i-1].t)&&Array.isArray(f.joints)&&f.joints.length===17&&
   f.joints.every(q=>q===null||(Array.isArray(q)&&q.length===2&&q.every(Number.isFinite))));
 });
}
function coachingNearest(frames,time,tolerance=.18){
 if(!frames.length)return null;
 let lo=0,hi=frames.length-1;
 while(lo<hi){const mid=(lo+hi)>>1;if(frames[mid].t<time)lo=mid+1;else hi=mid;}
 const a=frames[lo],b=frames[Math.max(0,lo-1)],f=Math.abs(a.t-time)<Math.abs(b.t-time)?a:b;
 return Math.abs(f.t-time)<=tolerance?f:null;
}
function renderCoaching(data){
 coachingPlaybackTimers.forEach(clearInterval);coachingPlaybackTimers=[];
 const root=document.getElementById("coachingReplay"), info=document.getElementById("coachingInfo");
 if(!root||!info)return;
 root.replaceChildren();
 info.textContent="Experimental 2D pose replay, independent of ball visibility. No validated 3D reconstruction or coach-approved correction yet.";
 if(!data){info.textContent+=" No coaching data for this analysis.";return;}
 let reference=null;const redraw=[];
 const exportButton=document.createElement("button");exportButton.type="button";exportButton.textContent="Save motion session JSON";
 exportButton.onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}));const a=document.createElement("a");a.href=url;a.download="rallysense-motion.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
 const input=document.createElement("input");input.type="file";input.accept=".json,application/json";input.setAttribute("aria-label","Load previous motion session");
 const refStatus=document.createElement("p");refStatus.textContent="Optional: load a previous session for comparison. Use the same camera angle and player end. Not a validated correction.";
 input.onchange=async()=>{reference=null;try{const file=input.files[0];if(!file||file.size>10*1024*1024)throw Error("Select a motion JSON under 10 MB");const candidate=JSON.parse(await file.text());if(!validateCoachingReference(candidate))throw Error("Invalid RallySense motion report");if((candidate.selection_mode==="solo_uncalibrated")!==(data.selection_mode==="solo_uncalibrated"))throw Error("Compare sessions with the same selection mode");reference=candidate;refStatus.textContent="Reference loaded. Elapsed-time alignment only; not stroke-phase aligned or coach approved.";}catch(e){refStatus.textContent=e.message;}redraw.forEach(fn=>fn());};
 root.append(exportButton,input,refStatus);
 const edges=[[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16],[0,5],[0,6]];
 function canvas(){const c=document.createElement("canvas");c.width=360;c.height=320;c.style.width="100%";c.style.maxWidth="360px";return c;}
 function paint(c,f,color){const ctx=c.getContext("2d");ctx.fillStyle="#101827";ctx.fillRect(0,0,c.width,c.height);
  if(!f){ctx.fillStyle="#aab8c8";ctx.fillText("No nearby observed sample",20,40);return;}
  const pt=q=>[180+q[0]*50,160+q[1]*50];
  ctx.strokeStyle=color;ctx.lineWidth=9;ctx.lineCap="round";
  for(const [a,b] of edges){if(!f.joints[a]||!f.joints[b])continue;ctx.beginPath();ctx.moveTo(...pt(f.joints[a]));ctx.lineTo(...pt(f.joints[b]));ctx.stroke();}
  ctx.fillStyle="#e1e8ef";for(const q of f.joints){if(!q)continue;ctx.beginPath();ctx.arc(...pt(q),4,0,2*Math.PI);ctx.fill();}
 }
 for(const [side,p] of Object.entries(data.players)){
  if(data.selection_mode==="solo_uncalibrated"&&side==="far")continue;
  const h=document.createElement("h4");h.textContent=data.selection_mode==="solo_uncalibrated"?"Solo subject (identity not verified)":side+" table end (not persistent identity)";root.append(h);
  if(!p.frames.length){const msg=document.createElement("p");msg.textContent=p.status;root.append(msg);continue;}
  const row=document.createElement("div");row.className="grid";
  const c=canvas(), refCanvas=canvas();
  for(const [title,cv] of [["Observed 2D avatar",c],["User-supplied reference (not corrected)",refCanvas]]){const col=document.createElement("div"),label=document.createElement("p");label.textContent=title;col.append(label,cv);row.append(col);}
  const slider=document.createElement("input");slider.type="range";slider.min=p.frames[0].t;slider.max=p.frames.at(-1).t;slider.step="any";slider.value=p.frames[0].t;slider.setAttribute("aria-label",side+" pose time in seconds");
  const play=document.createElement("button");play.type="button";play.textContent="Play ½ speed";
  const label=document.createElement("p");
  function draw(){const time=Number(slider.value),f=coachingNearest(p.frames,time),elapsed=time-p.frames[0].t;paint(c,f,"#8ab3ff");
   const frames=reference?.players[side]?.frames||[];
   paint(refCanvas,frames.length?coachingNearest(frames,frames[0].t+elapsed):null,"#5de0ca");
   label.textContent=time.toFixed(2)+" s · "+(f?("Sample "+f.t.toFixed(2)+" s · "+Object.entries(f.angles||{}).map(([k,v])=>k.replaceAll("_"," ")+": "+v+"° (raw 2D)").join(" · ")):"No nearby confident pose; gap not filled.");
  }
  let timer=null;
  function stop(){if(timer!==null){clearInterval(timer);timer=null;}play.textContent="Play ½ speed";}
  play.disabled=p.frames.length<2;
  play.onclick=()=>{if(timer!==null){stop();return;}if(Number(slider.value)>=Number(slider.max))slider.value=slider.min;
   const start=performance.now(),startT=Number(slider.value);play.textContent="Pause";
   timer=setInterval(()=>{slider.value=Math.min(Number(slider.max),startT+(performance.now()-start)/2000);
    draw();if(Number(slider.value)>=Number(slider.max))stop();
   },50);coachingPlaybackTimers.push(timer);};
  slider.addEventListener("input",()=>{stop();draw();});root.append(row,slider,play,label);redraw.push(draw);draw();
  const metrics=document.createElement("p");metrics.textContent=Object.entries(p.observations||{}).map(([k,v])=>k.replaceAll("_"," ")+": median "+v.median_deg+"°, 10–90% range "+v.p10_deg+"–"+v.p90_deg+"°").join(" · ")||"Insufficient joint coverage for summary.";root.append(metrics);
  for(const prompt of (p.prompts||[])){const note=document.createElement("p");note.textContent=prompt.message;root.append(note);}
  const events=document.createElement("p");events.textContent=(p.movement_candidates||[]).length+" experimental arm-motion intervals (not confirmed strokes).";root.append(events);
  for(const event of (p.movement_candidates||[]).slice(0,20)){const btn=document.createElement("button");btn.type="button";btn.textContent=event.arm+" "+event.start_t+"–"+event.end_t+" s";btn.onclick=()=>{stop();slider.value=Math.max(Number(slider.min),Math.min(Number(slider.max),event.start_t));draw();};root.append(btn);}
 }
 const practice=document.createElement("details");
 practice.id="generalPractice";
 practice.hidden=!!window.skipPracticeDrills?.();
 root.append(practice);
 const title=document.createElement("summary");title.textContent="General practice suggestions (not detected faults)";practice.append(title);
 for(const lesson of Object.values(data.lessons)){const p=document.createElement("p");p.textContent=lesson.title+": "+lesson.drill+" (coach review pending)";if(lesson.evidence)p.append(" "+lesson.evidence);if(lesson.source){const link=document.createElement("a");link.href=lesson.source;link.textContent=" Research source";link.target="_blank";link.rel="noopener noreferrer";p.append(link);}practice.append(p);}
}
