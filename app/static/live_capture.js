/* Camera capture only: use existing upload/calibration pipeline for delayed analysis. */
(()=> {
 const video=document.querySelector("#liveCamera"),start=document.querySelector("#cameraStart"),record=document.querySelector("#cameraRecord"),stop=document.querySelector("#cameraStop"),status=document.querySelector("#cameraStatus");
 let stream=null,recorder=null,timer=null;
 function close(){if(recorder&&recorder.state==="recording")recorder.stop();clearTimeout(timer);stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;record.disabled=true;}
 start.onclick=async()=>{try{close();stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:"environment"},width:{ideal:1280},height:{ideal:720},frameRate:{ideal:60}},audio:false});video.srcObject=stream;record.disabled=false;status.textContent="Camera ready";}catch(e){status.textContent="Camera unavailable: "+e.message;}};
 stop.onclick=close;
 record.onclick=()=>{if(!stream)return;try{const mime=["video/mp4","video/webm;codecs=vp8","video/webm"].find(t=>MediaRecorder.isTypeSupported(t));recorder=new MediaRecorder(stream,mime?{mimeType:mime}:{});const chunks=[];record.disabled=true;recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};recorder.onstop=()=>{clearTimeout(timer);const type=recorder.mimeType||"video/webm";const file=new File(chunks,"camera-"+Date.now()+(type.includes("mp4")?".mp4":".webm"),{type});const dt=new DataTransfer();dt.items.add(file);const input=document.querySelector("#video");input.files=dt.files;input.dispatchEvent(new Event("change"));status.textContent="Clip ready. Calibrate table and select Analyse video.";record.disabled=!stream;};recorder.start();status.textContent="Recording 10 seconds…";timer=setTimeout(()=>{if(recorder.state==="recording")recorder.stop();},10000);}catch(e){status.textContent=e.message;record.disabled=false;}};
 window.addEventListener("pagehide",close);
})();
