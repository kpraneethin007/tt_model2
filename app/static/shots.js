/* v0.8. All player measurements and user questions remain plain text. */
function renderShots(data) {
 const panel=document.getElementById('shotPanel'), report=data.intelligence;
 const video=document.getElementById('annotatedVideo');
 video.ontimeupdate=null;
 video.playbackRate=1;
 panel.replaceChildren();
 panel.dataset.job=data.job_id;
 panel.hidden=!report;
 if(!report)return;
 const add=(parent,tag,text)=>{
  const el=document.createElement(tag);
  if(text!=null)el.textContent=text;
  if(tag==='button')el.type='button';
  parent.append(el);return el;
 };
 add(panel,'h2','Shot review');
 add(panel,'p',report.status);
 if(!report.players.near)return;
 const name=side=>report.players[side]&&data.calibration.mode==='solo_uncalibrated'?'Solo player':side+' end';
 const info=add(panel,'details');add(info,'summary','Tracking details');
 add(info,'p','Audio '+report.audio+' · Racket '+report.racket_status+' · Validated classifier heads '+(report.heads.join(', ')||'unavailable'));
 add(info,'p','Times use the original video. Wrist coverage is the share of usable motion samples with a visible wrist. Phase names indicate estimates.');
 const jumps=add(panel,'div');jumps.className='grid';
 jumps.style.maxHeight='320px';jumps.style.overflowY='auto';
 const details=add(panel,'div');
 const picker=document.createElement('select');picker.setAttribute('aria-label','Player for CoachAI');
 let selected=null;
 for(const side of Object.keys(report.players)){
  if(side==='far'&&data.calibration.mode==='solo_uncalibrated')continue;
  const stats=report.players[side];
  add(picker,'option',name(side)+' · '+stats.candidates+' candidates').value=side;
  const shots=report.shots.filter(x=>x.player===side);
  shots.forEach((shot,index)=>{
   const btn=add(jumps,'button',name(side)+' · '+shot.t.toFixed(2)+' s · '+shot.stroke.replace('_',' '));
   btn.onclick=()=>{
    jumps.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
    selected=index;picker.value=side;details.replaceChildren();
    const seek=t=>{
     video.ontimeupdate=null;video.pause();
     if(!video.hidden)video.currentTime=Math.max(0,t-report.start);
     const slider=document.querySelector('[aria-label="'+side+' pose time in seconds"]');
     if(slider){slider.value=t;slider.dispatchEvent(new Event('input'));}
    };
    seek(shot.t);
    add(details,'h3',shot.arm+' arm · '+shot.hand+' side · probable spin '+shot.spin.join(' + '));
    add(details,'p',Math.round(shot.wrist_coverage*100)+'% wrist coverage · '+shot.duration_s+' s movement · '+shot.peak_speed.toFixed(2)+' torso lengths/s peak projected speed');
    const measurements=add(details,'details');add(measurements,'summary','Movement measurements');
    for(const [k,m] of Object.entries(shot.metrics))add(measurements,'p',k.replaceAll('_',' ')+' · '+m.min+' – '+m.max+' ('+m.samples+' samples)');
    add(measurements,'p','Available samples in 15 time slots · '+Object.entries(shot.masks).map(([k,n])=>k+' '+n).join(' · '));
    add(measurements,'p','Model scores · '+(Object.keys(shot.scores).length?JSON.stringify(shot.scores):'unavailable'));
    const phases=add(details,'div');phases.className='grid';
    for(const [key,t] of Object.entries(shot.phases)){
     const b=add(phases,'button',key.replaceAll('_',' ')+' · '+(t==null?'unavailable':t.toFixed(2)+' s'));
     b.disabled=t==null;b.onclick=()=>seek(t);
    }
    add(details,'p',shot.correction?shot.correction.correction:'No matched, coach-approved correction.');
    if(!video.hidden)add(details,'button','Replay this interval').onclick=()=>{
     seek(shot.start);video.scrollIntoView({block:'center'});video.playbackRate=.5;
     video.ontimeupdate=()=>{
      const t=video.currentTime+report.start;
      const slider=document.querySelector('[aria-label="'+side+' pose time in seconds"]');
      if(slider){slider.value=t;slider.dispatchEvent(new Event('input'));}
      if(t>=shot.end){video.pause();video.ontimeupdate=null;}
     };
     video.play().catch(()=>{});
    };
   };
  });
 }
 if(!report.shots.length)add(details,'p','No sustained movement detected. Try a short, stable view with one clearly visible player.');
 const audio=add(panel,'details');add(audio,'summary',report.contacts.length+' transient sounds · neighboring courts can interfere');
 for(const c of report.contacts)add(audio,'p',c.t.toFixed(3)+' s · '+c.label.replace('_',' ')+' · '+c.support);
 const track=add(panel,'details');add(track,'summary','Racket trajectory · '+report.rackets.filter(r=>r.center).length+' candidates');
 for(const r of report.rackets.filter(r=>r.center))add(track,'p',name(r.player)+' '+r.arm+' · frame '+r.frame+' · '+r.center.map(Math.round).join(', ')+' px · '+r.axis_deg.toFixed(1)+'° image axis · score '+r.confidence.toFixed(2));
 add(panel,'h3','Ask CoachAI');
 panel.append(picker);
 add(panel,'p','Select a movement above or ask about all movements for the selected player.');
 const scope=add(panel,'button','Use all movements');scope.onclick=picker.onchange=()=>{selected=null;details.replaceChildren();jumps.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed','false'));};
 const q=add(panel,'input');q.setAttribute('aria-label','Question for CoachAI');q.placeholder='How consistent is my recovery?';q.maxLength=500;
 const compare=add(panel,'details');add(compare,'summary','Compare with another session');
 add(compare,'p','Current job ID · '+data.job_id);
 const prior=add(compare,'input');prior.placeholder='Previous job ID';
 const label=add(compare,'label');const checked=add(label,'input');checked.type='checkbox';label.append(' Same player, camera and practice conditions');
 const ask=add(panel,'button','Ask CoachAI'), response=add(panel,'div');response.setAttribute('aria-live','polite');
 ask.onclick=async()=>{
  ask.disabled=true;response.replaceChildren();
  try{
   const r=await fetch('/api/coach/'+data.job_id,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({skip_drills:!!window.skipPracticeDrills?.(),question:q.value.trim()||q.placeholder,player:picker.value,index:selected,previous:prior.value.trim()||null,comparable:checked.checked})});
   const a=await r.json();if(!r.ok)throw Error(typeof a.detail==='string'?a.detail:'Check the session and question.');
   if(panel.dataset.job!==data.job_id)return;
   add(response,'p',a.message);add(response,'b',a.status);add(response,'p',window.skipPracticeDrills?.()?'Exercise suggestions are off for this profile.':a.drill);
   if(a.source?.startsWith('https://doi.org/')){const link=add(response,'a','Research context');link.href=a.source;link.target='_blank';link.rel='noopener';}
  }catch(e){add(response,'p',e.message);}finally{ask.disabled=false;}
 };
}
