const $=s=>document.querySelector(s);const form=$("#form"),status=$("#status"),results=$("#results"),run=$("#run");
fetch("/api/health").then(r=>r.json()).then(d=>{$("#health").classList.toggle("ready",d.status==="ok");$("#health").textContent=d.status==="ok"?"Engine ready":"Engine unavailable"}).catch(()=>$("#health").textContent="Engine unavailable");
const maxUploadBytes=4*1024**3;
let activeJob=null;
async function readJSON(r){const raw=await r.text();let d;try{d=JSON.parse(raw)}catch{throw new Error("Incomplete server response ("+r.status+")")}if(!r.ok)throw new Error(typeof d.detail==="string"?d.detail:"HTTP "+r.status);return d;}
function busy(on){$("#jobProgress").hidden=!on;if(!on)$("#jobProgress").value=0;run.disabled=on;$("#cancelJob").hidden=!on||!activeJob;run.textContent=on?"Analysing…":"Analyse video →";}
async function watch(id){activeJob=id;localStorage.setItem("rallysenseJob",id);busy(true);status.hidden=false;let errors=0;try{while(true){let d;try{d=await readJSON(await fetch("/api/jobs/"+id,{cache:"no-store"}));errors=0}catch(e){if(++errors>=5)throw e;status.textContent="Reconnecting to job "+id;await new Promise(r=>setTimeout(r,3000));continue;}status.textContent=(d.stage||d.status)+" · "+(d.progress||0)+"%";$("#jobProgress").value=d.progress||0;if(d.status==="completed"){render(d.result);results.hidden=false;status.textContent="Analysis complete";if(!$("#analysis").hidden)results.scrollIntoView({behavior:"smooth"});localStorage.removeItem("rallysenseJob");break;}if(["failed","cancelled"].includes(d.status)){localStorage.removeItem("rallysenseJob");status.textContent=d.detail||d.status;if(/table/i.test(status.textContent))$("#manualCalibration").open=true;break;}await new Promise(r=>setTimeout(r,2000));}}catch(e){status.textContent="Job status unavailable: "+e.message+"; refresh to reconnect.";}finally{activeJob=null;busy(false);}}
form.addEventListener("submit",async e=>{e.preventDefault();if(run.disabled)return;const f=new FormData(form);for(const k of ["stabilize","enable_pose","use_learned_model"])f.set(k,$("#"+k).checked?"true":"false");if(!f.get("duration_s"))f.delete("duration_s");busy(true);status.hidden=false;status.textContent="Uploading…";$("#feedback").scrollIntoView({block:"nearest"});$("#annotatedVideo").pause();results.hidden=true;try{const d=await uploadVideo(f);if(reviewId)history.replaceState(null,"",location.pathname+location.hash);await watch(d.job_id);}catch(e){status.textContent="Upload failed: "+e.message;busy(false);}});
$("#cancelJob").addEventListener("click",async()=>{if(activeJob)try{await readJSON(await fetch("/api/jobs/"+activeJob+"/cancel",{method:"POST"}));status.textContent="Cancelling…";}catch(e){status.textContent=e.message;}});
// A review link opens an existing report without resubmitting the recording.
const reviewId=new URLSearchParams(location.search).get("review");
const savedJob=localStorage.getItem("rallysenseJob");
window.addEventListener("DOMContentLoaded",async()=>{
  if(!/^[a-f0-9]{32}$/.test(reviewId||"")){
    if(savedJob)watch(savedJob);
    return;
  }
  busy(true);
  status.hidden=false;
  status.textContent="Opening saved analysis…";
  try{
    const job=await readJSON(await fetch("/api/jobs/"+reviewId,{cache:"no-store"}));
    if(job.status!=="completed")throw new Error("This analysis is "+job.status);
    render(job.result);
    results.hidden=false;
    status.textContent="Saved analysis";
    results.scrollIntoView({block:"start"});
  }catch(e){status.textContent="Cannot open analysis. "+e.message;}
  finally{busy(false);}
});

/* Report actual bytes sent rather than a simulated upload percentage. */
function uploadTimeout(file){return Math.max(300000,Math.ceil(file.size/262144)*1000);}
function uploadVideo(data){
 return new Promise((resolve,reject)=>{
  const file=data.get("video");
  if(!file||file.size>maxUploadBytes){reject(new Error("Select a video up to 4 GiB"));return;}
  const xhr=new XMLHttpRequest();xhr.open("POST","/api/analyze");xhr.timeout=uploadTimeout(file);
  xhr.upload.onprogress=e=>{if(e.lengthComputable){const p=Math.round(e.loaded/e.total*100);status.textContent="Uploading "+p+"%";$("#jobProgress").value=p;}};
  xhr.onload=()=>{try{const d=JSON.parse(xhr.responseText);if(xhr.status>=400)throw new Error(d.detail||"HTTP "+xhr.status);resolve(d);}catch(e){reject(e);}};
  xhr.onerror=()=>reject(new Error("Network connection lost"));xhr.ontimeout=()=>reject(new Error("Upload timed out"));xhr.send(data);
 });
}
