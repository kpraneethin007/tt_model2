const $=s=>document.querySelector(s);const form=$("#form"),status=$("#status"),results=$("#results"),run=$("#run");
fetch("/api/health").then(r=>r.json()).then(d=>$("#health").textContent=d.status==="ok"?"Analysis engine ready":"Engine unavailable").catch(()=>$("#health").textContent="Engine unavailable");
$("#video").addEventListener("change",e=>$("#fileName").textContent=e.target.files[0]?.name||"Choose a match video");
let activeJob=null;
async function readJSON(r){const raw=await r.text();let d;try{d=JSON.parse(raw)}catch{throw new Error("Incomplete server response ("+r.status+")")}if(!r.ok)throw new Error(typeof d.detail==="string"?d.detail:"HTTP "+r.status);return d;}
function busy(on){run.disabled=on;$("#cancelJob").hidden=!on||!activeJob;run.textContent=on?"Analysing…":"Analyse video →";}
async function watch(id){activeJob=id;localStorage.setItem("rallysenseJob",id);busy(true);status.hidden=false;let errors=0;try{while(true){let d;try{d=await readJSON(await fetch("/api/jobs/"+id,{cache:"no-store"}));errors=0}catch(e){if(++errors>=5)throw e;status.textContent="Reconnecting to job "+id;await new Promise(r=>setTimeout(r,3000));continue;}status.textContent=(d.stage||d.status)+" · "+(d.progress||0)+"% · Job "+id;$("#jobProgress").value=d.progress||0;if(d.status==="completed"){render(d.result);results.hidden=false;results.scrollIntoView({behavior:"smooth"});localStorage.removeItem("rallysenseJob");break;}if(["failed","cancelled"].includes(d.status)){localStorage.removeItem("rallysenseJob");status.textContent=d.detail||d.status;break;}await new Promise(r=>setTimeout(r,2000));}}catch(e){status.textContent="Job status unavailable: "+e.message+"; refresh to reconnect.";}finally{activeJob=null;busy(false);}}
form.addEventListener("submit",async e=>{e.preventDefault();if(run.disabled)return;const f=new FormData(form);for(const k of ["stabilize","enable_pose","use_learned_model"])f.set(k,$("#"+k).checked?"true":"false");if(!f.get("duration_s"))f.delete("duration_s");busy(true);status.hidden=false;status.textContent="Uploading…";results.hidden=true;try{const d=await uploadVideo(f);await watch(d.job_id);}catch(e){status.textContent="Upload failed: "+e.message;busy(false);}});
$("#cancelJob").addEventListener("click",async()=>{if(activeJob)try{await readJSON(await fetch("/api/jobs/"+activeJob+"/cancel",{method:"POST"}));status.textContent="Cancelling…";}catch(e){status.textContent=e.message;}});
const savedJob=localStorage.getItem("rallysenseJob");if(savedJob)window.addEventListener("DOMContentLoaded",()=>watch(savedJob));

/* Report actual bytes sent rather than a simulated upload percentage. */
function uploadVideo(data){
 return new Promise((resolve,reject)=>{
  const file=data.get("video");
  if(!file||file.size>100*1024*1024){reject(new Error("Select a video under 100 MB"));return;}
  const xhr=new XMLHttpRequest();xhr.open("POST","/api/analyze");xhr.timeout=300000;
  xhr.upload.onprogress=e=>{if(e.lengthComputable){const p=Math.round(e.loaded/e.total*100);status.textContent="Uploading "+p+"%";$("#jobProgress").value=p;}};
  xhr.onload=()=>{try{const d=JSON.parse(xhr.responseText);if(xhr.status>=400)throw new Error(d.detail||"HTTP "+xhr.status);resolve(d);}catch(e){reject(e);}};
  xhr.onerror=()=>reject(new Error("Network connection lost"));xhr.ontimeout=()=>reject(new Error("Upload timed out"));xhr.send(data);
 });
}
