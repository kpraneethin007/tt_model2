/* Interactive projection of model-estimated XYZ only. No 2D-to-depth fallback. */
function validateWorldPose(report){
 return report?.schema==="rallysense-world-pose-v1"&&Array.isArray(report.frames)&&report.frames.length<=1800&&report.frames.every((f,i)=>
  Number.isFinite(f?.t)&&(!i||f.t>report.frames[i-1].t)&&Array.isArray(f.joints)&&f.joints.length===17&&
  f.joints.every(q=>q===null||(Array.isArray(q)&&q.length===3&&q.every(v=>Number.isFinite(v)&&Math.abs(v)<10))));
}
function projectWorldPoint(q,yaw,pitch){
 const [x,y,z]=q;
 const a=x*Math.cos(yaw)+z*Math.sin(yaw),b=-x*Math.sin(yaw)+z*Math.cos(yaw);
 return [a,y*Math.cos(pitch)-b*Math.sin(pitch),y*Math.sin(pitch)+b*Math.cos(pitch)];
}
// Match only the visible reference limb directions to the observed player's
// median model-estimated segment lengths. This is an illustrative avatar
// retargeting transform, not a biomechanical correction or new measurement.
const WORLD_LIMB_CHAINS=[[5,7,9],[6,8,10],[11,13,15],[12,14,16]];
function worldLimbLengths(frames){
 const out={};
 for(const chain of WORLD_LIMB_CHAINS)for(let i=1;i<chain.length;i++){
  const [a,b]=[chain[i-1],chain[i]], values=[];
  for(const f of frames){const u=f.joints[a],v=f.joints[b];if(!u||!v)continue;
   const length=Math.hypot(...v.map((x,j)=>x-u[j]));
   if(Number.isFinite(length)&&length>.02&&length<2)values.push(length);
  }
  if(values.length>=5){values.sort((a,b)=>a-b);const m=Math.floor(values.length/2);out[a+":"+b]=(values[m]+values[Math.floor((values.length-1)/2)])/2;}
 }
 return out;
}
function retargetWorldFrame(frame,lengths){
 const source=frame.joints,joints=source.map(q=>q===null?null:[...q]);
 for(const chain of WORLD_LIMB_CHAINS)for(let i=1;i<chain.length;i++){
  const [a,b]=[chain[i-1],chain[i]],u=source[a],v=source[b],parent=joints[a];
  if(!u||!v||!parent)continue;
  const direction=v.map((x,j)=>x-u[j]),original=Math.hypot(...direction);
  if(!Number.isFinite(original)||original<1e-6)continue;
  const target=lengths[a+":"+b]??original;
  joints[b]=parent.map((x,j)=>x+direction[j]*target/original);
 }
 return {...frame,joints};
}
// Analytic two-link IK. Keep the reference bend plane and clamp unreachable targets.
// Missing joints and collinear bend planes retain the direction-based fallback.
function solveWorldChains(frame,lengths){
 const adjusted=retargetWorldFrame(frame,lengths);
 const sub=(a,b)=>a.map((x,i)=>x-b[i]);
 const add=(a,b,t)=>a.map((x,i)=>x+t*b[i]);
 for(const [a,b,c] of WORLD_LIMB_CHAINS){
  const [u,v,w]=[a,b,c].map(i=>frame.joints[i]);
  const l=lengths[a+":"+b],r=lengths[b+":"+c];
  if(!u||!v||!w||!l||!r)continue;
  const target=sub(w,u),d=Math.hypot(...target);
  if(d<1e-5)continue;
  const axis=target.map(x=>x/d),delta=sub(v,u);
  const pole=add(delta,axis,-delta.reduce((sum,x,i)=>sum+x*axis[i],0));
  const norm=Math.hypot(...pole);
  if(norm<1e-5)continue;
  const reach=Math.max(Math.abs(l-r)+1e-6,Math.min(d,l+r-1e-6));
  const along=(l*l-r*r+reach*reach)/(2*reach);
  adjusted.joints[b]=add(add(u,axis,along),pole,Math.sqrt(Math.max(0,l*l-along*along))/norm);
  adjusted.joints[c]=add(u,axis,reach);
 }
 return adjusted;
}
function mountWorldPoseViewer(){
 const root=document.getElementById("worldPoseViewer");if(!root)return;
 const el=(tag,text)=>{const e=document.createElement(tag);if(text)e.textContent=text;return e;};
 let actual=null,reference=null,elapsed=0,timer=null,lengths={};
 const info=el("p","Load estimated 3D motion from an upright, single-player recording. Drag the athlete to rotate. Reference files are user-supplied and not verified corrections. Camera angle controls rotate the estimated body, not the original video.");
 const status=el("p");status.setAttribute("aria-live","polite");
 const inputs=el("div");inputs.className="grid";
 const row=el("div");row.className="grid bodyStages";
 const options=el("div");options.className="bodyOptions";
 const style=el("select");style.setAttribute("aria-label","Avatar appearance");
 for(const title of ["Pearl mannequin","Training kit","Joint view"])style.append(el("option",title));
 const complete=el("input");complete.type="checkbox";complete.checked=true;
 const label=el("label"," Include lower-confidence limb estimates for display");label.prepend(complete);
 const quality=el("p");quality.className="hint";
 options.append(style,label);
 style.onchange=complete.onchange=()=>{complete.disabled=style.selectedIndex===2;render();};
 const canvases=[];
 for(const title of ["Observed model-estimated 3D","Reference model-estimated 3D"]){const column=el("div"),c=el("canvas");c.width=720;c.height=720;c.style.width="100%";c.setAttribute("aria-label",title);column.append(el("h4",title),c);row.append(column);canvases.push(c);}
 const controls=el("div");controls.className="grid";
 const range=(name,min,max,step,value)=>{const label=el("label",name),input=el("input");input.type="range";input.min=min;input.max=max;input.step=step;input.value=value;label.append(input);controls.append(label);return input;};
 const seek=range("Elapsed time (s)",0,0,.05,0),yaw=range("Rotate view",-180,180,1,0),pitch=range("Tilt view",-60,60,1,0);
 const play=el("button","Play ½ speed");play.type="button";play.disabled=true;
 const clock=el("p");
 const retarget=el("input");retarget.type="checkbox";retarget.disabled=true;
 const retargetLabel=el("label"," Match reference limb lengths to observed model estimates (illustrative, not a correction)");retargetLabel.prepend(retarget);
 const offsetLabel=el("label","Reference start offset (seconds)"),offset=el("input");offset.type="number";offset.step=".05";offset.value="0";offsetLabel.append(offset);
 const alignment=el("p");
 const overlay=el("input");overlay.type="checkbox";
 const overlayLabel=el("label"," Overlay reference on observed motion · orange marks show separation");
 overlayLabel.prepend(overlay);
 const presets=el("div");presets.className="viewButtons";
 for(const c of canvases){
  let drag=null;
  c.onpointerdown=e=>{
   drag=[e.clientX,e.clientY,+yaw.value,+pitch.value];
   c.setPointerCapture(e.pointerId);
  };
  c.onpointermove=e=>{
   if(!drag)return;
   yaw.value=((drag[2]+(e.clientX-drag[0])*.65+540)%360+360)%360-180;
   pitch.value=Math.min(90,Math.max(-60,drag[3]+(e.clientY-drag[1])*.4));
   render();
  };
  c.onlostpointercapture=c.onpointercancel=c.onpointerup=()=>{drag=null;};
 }
 for(const [name,y,p] of [["Front",0,0],["Side",90,0],["Rear",180,0],["Overhead",0,90]]){
  const b=el("button",name);b.type="button";presets.append(b);
  b.onclick=()=>{yaw.value=y;pitch.value=p;render();};
 }
 seek.step="any";pitch.max=90;
 for(const step of [-1,1]){
  const b=el("button",step<0?"Previous sample":"Next sample");b.type="button";presets.append(b);
  b.onclick=()=>{
   if(!actual?.frames.length)return;
   stop();
   const times=actual.frames.map(f=>f.t-actual.frames[0].t);
   const next=(step<0?times.reverse():times).find(t=>(t-Number(seek.value))*step>1e-6);
   if(next!=null){seek.value=next;render();}
  };
 }
 overlay.onchange=render;
 function updateComparison(){lengths=worldLimbLengths(actual?.frames||[]);retarget.disabled=!reference||Object.keys(lengths).length===0;if(retarget.disabled)retarget.checked=false;}

 function duration(){return actual?.frames.length?actual.frames.at(-1).t-actual.frames[0].t:0;}
 function stop(){if(timer!==null){clearInterval(timer);timer=null;}play.textContent="Play ½ speed";}
 function render(){
  elapsed=Number(seek.value);clock.textContent=elapsed.toFixed(2)+" seconds elapsed · no interpolation across missing samples";
  const referenceOffset=Number(offset.value)||0;
  alignment.textContent=retarget.checked?"Reference adapted using "+Object.keys(lengths).length+"/8 observed median limb lengths; unreviewed comparison only.":"Reference uses its original model-estimated coordinates. Set an offset to manually align motions.";
  const radians=Math.PI/180;
  const project=q=>projectWorldPoint(q,+yaw.value*radians,+pitch.value*radians);
  const messages=[];
  const skeleton=style.selectedIndex===2;
  const showHints=complete.checked&&!skeleton;
  canvases[1].parentElement.hidden=!reference;
  row.classList.toggle("paired",!!reference);
  for(const e of [offsetLabel,retargetLabel,overlayLabel,alignment])e.hidden=!reference;
  let observed=null;
  const poses=[actual,reference].map((report,i)=>{
    if(!report?.frames.length)return null;
    const t=report.frames[0].t+elapsed+(i?referenceOffset:0);
    let f=coachingNearest(report.frames,t,.075);
    if(f&&!skeleton)f=Athlete.soften(report.frames,f,showHints);
    if(!f)return null;
    return i&&retarget.checked?solveWorldChains(f,lengths):f;
  });
  let radius=1.09;
  for(const f of poses)if(f)for(const q of f.joints)if(q){
    const [x,y]=project(q);
    radius=Math.max(radius,Math.abs(x)+.20,Math.abs(y)+.20);
  }
  const scale=360/radius;
  const screen=q=>{
    const [x,y,z]=project(q);
    return [360+x*scale,368+y*scale,z*scale];
  };
  const edges=[[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16],[0,5],[0,6]];
  function line(ctx,a,b,color,size){
    if(!a||!b)return;
    ctx.strokeStyle=color;ctx.lineWidth=size;ctx.lineCap="round";
    ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();
  }
  for(const [i,f] of poses.entries()){
    if(i&&!reference)continue;
    const canvas=canvases[i],ctx=canvas.getContext("2d",{willReadFrequently:true});
    const report=i?reference:actual;
    if(!f||![5,6,11,12].every(k=>f.joints[k])||
       f.joints[5][1]+f.joints[6][1]>=f.joints[11][1]+f.joints[12][1]){
      ctx.fillStyle="#e7eff1";ctx.fillRect(0,0,720,720);
      ctx.fillStyle="#39545b";ctx.font="22px system-ui";ctx.textAlign="center";
      ctx.fillText(report?"No reliable upright pose at this time":"Load a motion to begin",360,360);
      continue;
    }
    const points=f.joints.map(q=>q&&screen(q));
    if(!i)observed=points;
    if(!skeleton){
      Athlete.render(ctx,f,screen,{sport:style.selectedIndex===1,reference:!!i,hints:showHints});
      const missing=f.joints.flatMap((q,k)=>q||k===1||k===2?[]:[k]);
      const filled=missing.filter(k=>showHints&&Array.isArray(f.avatar?.[k])).length;
      if(missing.length)messages.push((i?"Reference":"Player")+" · "+filled+" lower-confidence joints shown, "+(missing.length-filled)+" unavailable.");
    }else{
      ctx.fillStyle="#101827";ctx.fillRect(0,0,720,720);
      for(const [a,b] of edges)line(ctx,points[a],points[b],i?"#5de0ca":"#b9d1eb",9);
      for(const p of points)if(p){
        ctx.fillStyle="#fff";ctx.beginPath();ctx.arc(p[0],p[1],8,0,Math.PI*2);ctx.fill();
      }
    }
    if(i&&overlay.checked&&observed){
      const left=canvases[0].getContext("2d");
      for(const [a,b] of edges)line(left,points[a],points[b],skeleton?"#5de0ca":"#047866",6);
      for(const k of [7,8,9,10,13,14,15,16])line(left,observed[k],points[k],"#f47836",4);
    }
  }
  quality.textContent=skeleton?"Only confidence-gated joints are shown.":
    messages.join(" ")+" Drag to rotate. Body shape, hands and shoes are illustrative. High-rate motion is smoothed for display only.";
 }
 for(const [i,title] of ["Observed motion JSON","Reference motion JSON"].entries()){
  const label=el("label",title),input=el("input");input.type="file";input.accept=".json,application/json";label.append(input);inputs.append(label);
  input.onchange=async()=>{stop();if(i)reference=null;else actual=null;
   try{const file=input.files[0];if(!file||file.size>10*1024*1024)throw Error("Choose a JSON file under 10 MB");const report=JSON.parse(await file.text());if(!validateWorldPose(report)||!report.frames.length)throw Error("No valid estimated 3D frames");if(i)reference=report;else actual=report;status.textContent=title+" loaded: "+report.frames.length+" samples.";}
   catch(e){status.textContent=e.message;}
   updateComparison();seek.max=duration();seek.value=0;play.disabled=!actual||duration()<=0;render();
  };
 }
 play.onclick=()=>{if(timer!==null){stop();return;}if(Number(seek.value)>=duration())seek.value=0;
  const start=performance.now(),t0=Number(seek.value);play.textContent="Pause";
  timer=setInterval(()=>{seek.value=Math.min(duration(),t0+(performance.now()-start)/2000);render();if(Number(seek.value)>=duration()-.025)stop();},50);};
 seek.oninput=()=>{stop();render();};yaw.oninput=render;pitch.oninput=render;retarget.onchange=render;offset.oninput=()=>{stop();render();};
 root.addEventListener("rallysense-world-pose",event=>{
  const {target,report}=event.detail||{};
  if(!["actual","reference"].includes(target)||!validateWorldPose(report)||!report.frames.length)return;
  stop();if(target==="actual")actual=report;else reference=report;
  status.textContent="Extracted "+target+" loaded: "+report.frames.length+" model-estimated samples.";
  updateComparison();seek.max=duration();seek.value=0;play.disabled=!actual||duration()<=0;render();
 });
 root.addEventListener("clear-comparison",()=>{
  stop();actual=null;reference=null;imports.open=true;offset.value=0;seek.value=0;play.disabled=true;
  for(const input of inputs.querySelectorAll("input"))input.value="";
  status.textContent="";updateComparison();render();
 });
 const imports=el("details");imports.open=true;
 imports.append(el("summary","Import motion files"),info,inputs);
 root.addEventListener("rallysense-world-pose",()=>{if(actual)imports.open=false;});
 root.append(imports,status,options,row,quality,play,presets,clock,controls,offsetLabel,retargetLabel,overlayLabel,alignment);render();
}
if(typeof document!=="undefined")document.addEventListener("DOMContentLoaded",mountWorldPoseViewer);
