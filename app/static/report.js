/* Result rendering and trajectory charts. */
function metric(label,value,sub){return '<div class="metric"><small>'+label+'</small><b>'+value+'</b><em>'+sub+'</em></div>'}
function render(d){renderShots(d);window.renderPracticeReport?.(d);renderCoaching(d.coaching);renderAdvanced(d);renderPoseMetrics(d.pose_metrics,d.calibration?.mode);$("#job").textContent="JOB "+d.job_id;const s=d.summary;$("#diagnostics").textContent=(d.diagnostics?.warnings||[]).join(" ")+" Frames analysed: "+(d.diagnostics?.frames??"unknown")+". Ball samples: "+(d.pose_only?"not measured":(d.diagnostics?.ball_samples??"unknown"));const pv=$("#annotatedVideo");pv.hidden=!d.outputs.preview;if(d.outputs.preview)pv.src=d.outputs.preview;else pv.removeAttribute("src");renderCourt(d);renderClips(d);
  document.querySelectorAll('#results .ball').forEach(el => el.hidden = !!d.pose_only);
  const pose = metric("Pose samples",d.poses.length,"Player movement");
  const movements = metric("Movements",d.intelligence?.shots?.length ?? "—","Possible shots");
  const cards = d.pose_only ? [
    movements, pose, metric("Frames", d.diagnostics?.frames ?? "—","Video analysed")
  ] : [
    metric("Rallies",s.rallies.count,"Detected segments"),
    metric("Shots per rally",s.rallies.avg_shots,"Estimated average"),
    metric("Ball tracked",Math.round(s.ball.share_of_all_frames*100)+"%","Frames with tracking"),
    pose
  ];
  $("#metrics").innerHTML=cards.join("");
  const speed=d.image_plane_speed;
  const avg=speed.length?Math.round(speed.reduce((a,x)=>a+x.image_speed_px_s,0)/speed.length):null;
  $("#technical").textContent="Processing speed · "+(s.processing.frames_per_s||"—")+" frames/s"+
    (avg===null?"":" · Average ball speed on screen · "+avg+" px/s");
  draw(d.trajectory);const dl=d.outputs;$("#downloads").innerHTML=[["Ball track CSV",dl.ball_track],["Rallies JSON",dl.rallies],["Summary JSON",dl.summary],["Annotated preview",dl.preview],["Pose JSON",dl.poses]].filter(x=>x[1] && !(d.pose_only && [dl.ball_track,dl.rallies].includes(x[1]))).map(x=>'<a href="'+x[1]+'" target="_blank">'+x[0]+' ↗</a>').join("");$("#rallies").innerHTML=d.rallies.length?d.rallies.map(r=>'<div class="rally"><b>Rally '+r.index+'</b> · '+r.duration_s+' s · '+r.shots_estimate+' shots · '+r.bounces.length+' bounces <small class="muted"> · '+r.start_t+'–'+r.end_t+' s</small></div>').join(""):'<p class="muted">No rallies passed current event filters.</p>';$("#poseStatus").textContent="Pose engine: "+d.pose_status+". RTMPose is optional and requires model download on first use.";$("#poseSummary").textContent=d.poses.length+" pose samples returned. This is keypoint output, not yet a validated biomechanics score."}
function draw(points){const c=$("#plot"),ctx=c.getContext("2d"),w=c.width,h=c.height;ctx.clearRect(0,0,w,h);ctx.strokeStyle="#263b54";ctx.lineWidth=1;for(let i=1;i<5;i++){ctx.beginPath();ctx.moveTo(30,i*h/5);ctx.lineTo(w-20,i*h/5);ctx.stroke()}if(!points.length){ctx.fillStyle="#aab8c8";ctx.fillText("No ball trajectory detected",30,40);return}const xs=points.map(p=>p.x),ys=points.map(p=>p.y),xmin=xs.reduce((u,v)=>Math.min(u,v)),xmax=xs.reduce((u,v)=>Math.max(u,v)),ymin=ys.reduce((u,v)=>Math.min(u,v)),ymax=ys.reduce((u,v)=>Math.max(u,v));ctx.strokeStyle="#5de0ca";ctx.lineWidth=3;ctx.beginPath();points.forEach((p,i)=>{const x=30+(p.x-xmin)/(xmax-xmin||1)*(w-60),y=20+(p.y-ymin)/(ymax-ymin||1)*(h-40);if(i===0||p.frame-points[i-1].frame>1)ctx.moveTo(x,y);else ctx.lineTo(x,y)});ctx.stroke();ctx.fillStyle="#8ab3ff";const p=points[points.length-1];ctx.beginPath();ctx.arc(30+(p.x-xmin)/(xmax-xmin||1)*(w-60),20+(p.y-ymin)/(ymax-ymin||1)*(h-40),5,0,Math.PI*2);ctx.fill()}

