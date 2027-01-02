/* Experimental, opt-in browser inference from a local solo-practice video.
   MediaPipe world XYZ are model estimates, never generated from 2D pixels.
   SDK assets are fetched only after the user explicitly starts analysis. */
const WORLD_COCO_TO_MP=[0,2,5,7,8,11,12,13,14,15,16,23,24,25,26,27,28];
function convertBrowserWorldPose(prediction,threshold=.5){
 const worlds=prediction?.worldLandmarks, images=prediction?.landmarks;
 if(worlds?.length!==1||images?.length!==1||worlds[0]?.length!==33||images[0]?.length!==33)return null;
 const joints=WORLD_COCO_TO_MP.map(i=>{
  const w=worlds[0][i],p=images[0][i],q=[w?.x,w?.y,w?.z];
  // The Web API exposes visibility; model-level presence gating is configured below.
  if(!Number.isFinite(p?.visibility)||p.visibility<threshold||!q.every(v=>Number.isFinite(v)&&Math.abs(v)<10))return null;
  if(w.visibility!==undefined&&(!Number.isFinite(w.visibility)||w.visibility<threshold))return null;
  return q;
 });
 return [5,6,11,12].every(i=>joints[i]!==null)?joints:null;
}
function browserWorldReport(frames){
 return {schema:"rallysense-world-pose-v1",source:"MediaPipe Pose Landmarker Web world landmarks",
  dimension:"model-estimated 3D, hip-relative",units:"model-estimated meters, not calibrated",
  reference_status:"unreviewed",frames,
  limitations:"Solo fixed-camera clip; ambiguous detections omitted. Model-inferred depth; no validated 3D accuracy or persistent identity."};
}
function waitVideoEvent(video,event,trigger){
 return new Promise((resolve,reject)=>{
  let timeout;
  function cleanup(){clearTimeout(timeout);video.removeEventListener(event,ok);video.removeEventListener("error",bad);}
  function ok(){cleanup();resolve();}
  function bad(){cleanup();reject(Error("Video decode failed or timed out"));}
  video.addEventListener(event,ok,{once:true});video.addEventListener("error",bad,{once:true});
  timeout=setTimeout(bad,10000);
  try{trigger();}catch(e){cleanup();reject(e);}
 });
}
async function extractBrowserWorldPose(videoFile,modelFile,startSeconds,progress,shouldCancel){
 const base="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0";
 const {FilesetResolver,PoseLandmarker}=await import(base+"/vision_bundle.mjs");
 if(shouldCancel())throw Error("Cancelled");
 const vision=await FilesetResolver.forVisionTasks(base+"/wasm");
 const detector=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetBuffer:new Uint8Array(await modelFile.arrayBuffer()),delegate:"CPU"},
  runningMode:"VIDEO",numPoses:2,minPoseDetectionConfidence:.5,minPosePresenceConfidence:.5,minTrackingConfidence:.5});
 let url=null;
 const video=document.createElement("video");
 video.muted=true;video.playsInline=true;video.preload="auto";
 try{
  if(shouldCancel())throw Error("Cancelled");
  url=URL.createObjectURL(videoFile);
  await waitVideoEvent(video,"loadeddata",()=>{video.src=url;video.load();});
  if(!Number.isFinite(video.duration)||video.duration<=startSeconds)throw Error("Start time is beyond the video");
  const end=Math.min(startSeconds+60,video.duration),frames=[];
  let attempted=0;
  for(let i=0;startSeconds+i/10<end;i++){
   if(shouldCancel())throw Error("Cancelled");
   const t=startSeconds+i/10;
   if(Math.abs(video.currentTime-t)>.001||video.readyState<2)await waitVideoEvent(video,"seeked",()=>{video.currentTime=t;});
   const prediction=detector.detectForVideo(video,Math.round(i*100));
   const joints=convertBrowserWorldPose(prediction);attempted++;
   if(joints)frames.push({t,joints});
   if(i%5===0){progress(attempted,frames.length,Math.ceil((end-startSeconds)*10));await new Promise(r=>setTimeout(r,0));}
  }
  if(!frames.length)throw Error("No confident single-player pose samples; try a closer, cropped video");
  progress(attempted,frames.length,attempted);
  return {...browserWorldReport(frames),attempted_samples:attempted,sample_target_fps:10};
 }finally{
  try{detector.close();}finally{video.removeAttribute("src");video.load();if(url)URL.revokeObjectURL(url);}
 }
}
function mountWorldPoseExtraction(){
 const root=document.getElementById("worldPoseExtraction");if(!root)return;
 const el=(tag,text)=>{const e=document.createElement(tag);if(text)e.textContent=text;return e;};
 const info=el("p","Optional experimental on-device 3D extraction. Use a fixed camera and crop the clip to one player. Choose a local MediaPipe Pose Landmarker .task model. The SDK downloads from jsDelivr and may send Google usage/performance metrics; the inference runs on your device. No video is sent to RallySense by this tool. Review applicable model terms before use.");
 const docs=el("a","Official model and setup documentation");docs.href="https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker";docs.target="_blank";docs.rel="noopener noreferrer";
 const model=el("input");model.type="file";model.accept=".task";const ml=el("label","Local .task model");ml.append(model);
 const video=el("input");video.type="file";video.accept="video/*";const vl=el("label","Single-player video");vl.append(video);
 const start=el("input");start.type="number";start.min="0";start.step=".1";start.value="0";const sl=el("label","Start seconds (up to 60 seconds analysed)");sl.append(start);
 const role=el("select");for(const [value,title] of [["actual","Observed player"],["reference","Unreviewed reference"]]){const o=el("option",title);o.value=value;role.append(o);}const rl=el("label","Load output as");rl.append(role);
 const consent=el("input");consent.type="checkbox";const cl=el("label"," I agree to load MediaPipe and its disclosed metrics processing.");cl.prepend(consent);
 const run=el("button","Generate estimated 3D motion");run.type="button";
 const cancel=el("button","Cancel");cancel.type="button";cancel.disabled=true;
 const save=el("button","Save 3D motion JSON");save.type="button";save.disabled=true;
 const status=el("p");status.setAttribute("aria-live","polite");
 let cancelled=false,last=null;
 cancel.onclick=()=>{cancelled=true;status.textContent="Cancellation requested";};
 save.onclick=()=>{if(!last)return;const url=URL.createObjectURL(new Blob([JSON.stringify(last)],{type:"application/json"}));const a=el("a");a.href=url;a.download="rallysense-world-pose.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
 run.onclick=async()=>{
  const mf=model.files[0],vf=video.files[0]||document.getElementById("video")?.files[0],t=Number(start.value),target=role.value;
  if(!consent.checked){status.textContent="Consent is required before loading the SDK.";return;}
  if(!mf||mf.size>30*1024*1024||!vf||vf.size>100*1024*1024||!Number.isFinite(t)||t<0){status.textContent="Choose a .task model under 30 MB, video under 100 MB, and a valid start time.";return;}
  cancelled=false;last=null;save.disabled=true;run.disabled=true;cancel.disabled=false;
  status.textContent="Loading optional model and runtime…";
  try{
   const report=await extractBrowserWorldPose(vf,mf,t,(n,valid,total)=>{status.textContent=n+"/"+total+" samples attempted · "+valid+" confident poses";},()=>cancelled);
   if(cancelled)throw Error("Cancelled");
   if(!validateWorldPose(report))throw Error("Model output failed validation");
   last=report;save.disabled=false;document.getElementById("worldPoseViewer").dispatchEvent(new CustomEvent("rallysense-world-pose",{detail:{target,report}}));
   status.textContent=report.frames.length+"/"+report.attempted_samples+" samples retained. Loaded as "+target+"; not measured depth or a verified correction.";
  }catch(e){status.textContent=e.message||String(e);}
  finally{run.disabled=false;cancel.disabled=true;}
 };
 root.append(info,docs,ml,vl,el("p","If no separate video is chosen, use the main upload selection."),sl,rl,cl,run,cancel,save,status);
}
if(typeof document!=="undefined")document.addEventListener("DOMContentLoaded",mountWorldPoseExtraction);
