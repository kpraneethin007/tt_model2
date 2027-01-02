/* Local preview, server fallback and corner selection. */
const preview=$("#calibrationPreview"),pc=preview.getContext("2d"),msg=$("#previewMessage");
let taps=[],ready=false,frameImage=null,revision=0,controller=null;
function paintCalibration(){pc.clearRect(0,0,preview.width,preview.height);if(!ready||!frameImage)return;pc.drawImage(frameImage,0,0);pc.fillStyle="#00ff88";pc.strokeStyle="#00ff88";pc.lineWidth=3;pc.beginPath();taps.forEach(([x,y],i)=>i?pc.lineTo(x,y):pc.moveTo(x,y));if(taps.length===4)pc.closePath();pc.stroke();for(const [x,y] of taps){pc.beginPath();pc.arc(x,y,Math.max(4,preview.width/120),0,Math.PI*2);pc.fill();}}
function resetCalibration(){taps=[];$("#corners").value="";paintCalibration();}
async function serverCalibration(){const file=$("#video").files[0];if(!file||file.size>maxUploadBytes){msg.textContent="Choose a video up to 4 GiB.";return;}const rev=++revision;if(controller)controller.abort();controller=new AbortController();const timer=setTimeout(()=>controller.abort(),uploadTimeout(file));ready=false;frameImage=null;resetCalibration();msg.textContent=file?"Extracting frame from video…":"Choose a video first.";if(!file)return;try{const f=new FormData();f.append("video",file);f.append("start_s",form.elements.start_s.value||"0");const r=await fetch("/api/calibration/frame",{method:"POST",body:f,signal:controller.signal});if(!r.ok){const d=await r.json().catch(()=>({}));throw new Error(d.detail||"HTTP "+r.status);}const blob=await r.blob();const img=await createImageBitmap(blob);if(rev!==revision){img.close();return;}frameImage=img;preview.width=img.width;preview.height=img.height;ready=true;paintCalibration();msg.textContent="Frame ready. Tap four corners around the table."; }catch(e){if(rev===revision)msg.textContent="Preview unavailable: "+e.message+". Try another start time or MP4 clip.";}finally{clearTimeout(timer);}}
$("#video").addEventListener("change",()=>{ready=false;resetCalibration();loadCalibration();});
$("#manualCalibration").addEventListener("toggle",()=>{if($("#manualCalibration").open&&!ready)loadCalibration();});
form.elements.start_s.addEventListener("change",()=>{ready=false;resetCalibration();if($("#manualCalibration").open)loadCalibration();});
$("#reloadFrame").addEventListener("click",loadCalibration);
$("#resetCorners").addEventListener("click",resetCalibration);
preview.addEventListener("click",e=>{if(!ready||!frameImage)return;if(taps.length===4)resetCalibration();const r=preview.getBoundingClientRect();taps.push([Math.round((e.clientX-r.left)*preview.width/r.width),Math.round((e.clientY-r.top)*preview.height/r.height)]);paintCalibration();$("#corners").value=taps.length===4?taps.map(p=>p.join(",")).join(";"):"";});

const local=$("#localPreview");let localURL=null;
function loadCalibration(){
  const file=$("#video").files[0];if(!file)return;
  ++revision;if(controller)controller.abort();ready=false;frameImage=null;resetCalibration();
  if(localURL)URL.revokeObjectURL(localURL);
  localURL=URL.createObjectURL(file);local.src=localURL;local.load();
  msg.textContent="Loading local video. If blank, press Play, pause, then Capture displayed frame.";
}
function captureLocal(){
  if(local.readyState<2||!local.videoWidth||local.seeking){msg.textContent="Video frame not ready. Play and pause the video first.";return;}
  local.pause();
  const c=document.createElement("canvas");c.width=local.videoWidth;c.height=local.videoHeight;
  try{c.getContext("2d").drawImage(local,0,0);const pixels=c.getContext("2d").getImageData(0,0,c.width,c.height).data;let min=255,max=0;for(let i=0;i<pixels.length;i+=64){min=Math.min(min,pixels[i],pixels[i+1],pixels[i+2]);max=Math.max(max,pixels[i],pixels[i+1],pixels[i+2]);}if(max-min<8)throw new Error("Blank decoded frame");frameImage=c;preview.width=c.width;preview.height=c.height;ready=true;taps=[];$("#corners").value="";form.elements.start_s.value=local.currentTime.toFixed(2);paintCalibration();msg.textContent="Frame ready. Tap four table corners below.";}catch(e){ready=false;msg.textContent=e.message+". Try playing the video or use server preview.";}
}
local.addEventListener("loadeddata",()=>{const t=Number(form.elements.start_s.value)||0;if(t>0&&t<local.duration)local.currentTime=t;else captureLocal();});
local.addEventListener("seeked",captureLocal);
local.addEventListener("error",()=>{msg.textContent="Browser cannot decode this video. Use server preview or a compatible MP4.";});
$("#captureFrame").addEventListener("click",captureLocal);
$("#serverFrame").addEventListener("click",serverCalibration);
