/* Profiles and aggregate history stay in this browser. No names or history in requests. */
(() => {
  const storageKey = 'rallysense.practice.v1';
  const root = document.querySelector('#practice');
  const add = (parent, tag, text) => {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (tag === 'button') el.type = 'button';
    parent.append(el);
    return el;
  };
  function field(parent, title, choices) {
    const label = add(parent, 'label', title);
    const input = add(label, choices ? 'select' : 'input');
    if (choices) for (const value of choices) add(input,'option',value).value = value;
    else input.maxLength = 48;
    return input;
  }
  function check(parent, text) {
    const label = add(parent,'label');
    const input = add(label,'input');
    input.type = 'checkbox';
    label.append(' '+text);
    return input;
  }
  const signed = value => (value>0?'+':'') + value.toFixed(3);
  const metricName = key => ({
    duration_s:'Movement duration (s)', recovery_s:'Wrist return (s)',
    preparation_s:'Pre-swing observation (s)',peak_speed:'Peak speed (torso lengths/s)'
  })[key] || key.replace('_excursion',' range').replace('_deg',' (°)').replace('_torso',' (torso lengths)').replaceAll('_',' ');

  const profileBox = document.querySelector('#profileBox');
  add(profileBox,'h2','Player profiles');
  add(profileBox,'p','Use a nickname. Profiles and saved summaries are visible to anyone using this browser. Videos and joint positions are excluded from history.');
  let profiles = [];
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (Array.isArray(saved)) profiles = saved;
  } catch {}
  const choose = field(profileBox,'Saved profile',[]);
  const fields = add(profileBox,'div'); fields.className='grid';
  const inputs = {
    alias:field(fields,'Nickname'),arm:field(fields,'Playing arm',['right','left']),
    level:field(fields,'Experience',['beginner','intermediate','advanced']),
    style:field(fields,'Style',['all-round','attack','defence']),
    grip:field(fields,'Grip',['shakehand','penhold','other']),
    equipment:field(fields,'Equipment (optional)'),height:field(fields,'Height in cm (optional)'),
    reach:field(fields,'Arm span in cm (optional)')
  };
  for(const key of ['height','reach']){
    Object.assign(inputs[key],{type:'number',min:40,max:300,step:0.1});
  }
  const limited = check(profileBox,'I have movement restrictions. Skip exercise recommendations.');
  add(profileBox,'p','Body measurements and equipment are notes. The overlay uses observed proportions. Only playing arm, level, style, grip and exercise preference accompany the stroke and feed selection.');
  const save = add(profileBox,'button','Save profile');
  const remove = add(profileBox,'button','Delete profile and history');
  const status = add(profileBox,'p');status.setAttribute('role','status');
  const history = add(profileBox,'div');
  const current = () => profiles.find(p=>p.id===choose.value);
  window.skipPracticeDrills=()=>!!current()?.limited;
  const library = add(profileBox,'details');
  add(library,'summary','Practice library · general ideas awaiting coach review');
  const exercise = add(library,'div');
  let lessons;
  async function libraryView(){
    exercise.replaceChildren();
    const p=current();
    if(p?.limited){add(exercise,'p','Exercise suggestions are off for this profile.');return;}
    if(!library.open)return;
    try{
      if(!lessons){
        const response=await fetch('/api/coach/library');
        if(!response.ok)throw Error();
        lessons=await response.json();
      }
    }catch{add(exercise,'p','Library unavailable. Reopen to retry.');return;}
    if(current()!==p||!library.open)return;
    exercise.replaceChildren();
    const select=field(exercise,'Choose a practice focus',lessons.map(x=>x.technique));
    const body=add(exercise,'div');
    select.onchange=()=>{
      body.replaceChildren();
      const item=lessons[select.selectedIndex];
      add(body,'h3',item.review_question);
      add(body,'p',item.drill);
      add(body,'p',item.exception);
      if(item.source?.startsWith('https://doi.org/')){
        const link=add(body,'a','Related research · general context only');
        link.href=item.source;link.target='_blank';link.rel='noopener noreferrer';
      }
      if(!p)return;
      const log=add(body,'p');
      const done=add(body,'button','Log practice');
      const undo=add(body,'button','Undo last entry');
      function display(){
        const entries=p.drills?.[item.id]||[];
        log.textContent=entries.length+(entries.length===1?' practice logged':' practices logged')+(entries.length?' · last '+entries.at(-1):'');
        undo.disabled=!entries.length;
      }
      function change(addEntry){
        const dates=[...(p.drills?.[item.id]||[])];
        if(addEntry)dates.push(new Date().toLocaleDateString());else dates.pop();
        const prior=p.drills;
        p.drills={...prior,[item.id]:dates};
        if(!persist(profiles))p.drills=prior;
        display();
      }
      done.onclick=()=>change(true);undo.onclick=()=>change(false);
      display();
    };
    select.onchange();
  }
  library.ontoggle=libraryView;
  let data = null, version = 0, timer;
  function persist(list) {
    try {
      localStorage.setItem(storageKey,JSON.stringify(list));
      profiles=list;
      return true;
    } catch {
      status.textContent='Storage unavailable. Check browser permissions or free up space.';
      return false;
    }
  }
  function historyView() {
    history.replaceChildren();
    const p=current();
    if (!p) return;
    add(history,'h3','Saved practice sets');
    if (!p.history.length) add(history,'p','Select repetitions in a video report to start a baseline.');
    for (const row of p.history.slice().reverse()) {
      const d=add(history,'details');
      add(d,'summary',row.date+' · '+row.label+' · '+row.count+' repetitions');
      for(const [key,v] of Object.entries(row.stats)) add(d,'p',metricName(key)+' · '+v.median+' median · '+v.sd+' SD · n = '+v.n);
      add(d,'button','Remove this set').onclick=()=>{
        if(!confirm('Remove this practice set?'))return;
        if(persist(profiles.map(x=>x===p?{...x,history:x.history.filter(s=>s!==row)}:x)))refresh();
      };
    }
  }
  function refresh(id=choose.value) {
    choose.replaceChildren();
    add(choose,'option','New player').value='';
    for (const p of profiles) add(choose,'option',p.alias).value=p.id;
    choose.value=id || '';
    const p=current();
    for(const [key,el] of Object.entries(inputs)) el.value=p?.[key]??el.options?.[0]?.value??'';
    limited.checked=!!p?.limited;
    remove.disabled=!p;
    historyView();
    libraryView();
    const general=document.querySelector('#generalPractice');
    if(general)general.hidden=!!p?.limited;
    document.querySelector('#shotPanel [aria-live]')?.replaceChildren();
    renderPractice();
  }
  choose.onchange=()=>{status.textContent='';refresh();};
  save.onclick=()=>{
    const p = Object.fromEntries(Object.entries(inputs).map(([k,v])=>[k,v.value.trim()]));
    if(!p.alias || profiles.some(x=>x.alias===p.alias && x.id!==choose.value)){
      status.textContent='Enter a unique nickname.';return;
    }
    if(!inputs.height.reportValidity()||!inputs.reach.reportValidity()) return;
    p.limited=limited.checked;
    p.id=choose.value||crypto.getRandomValues(new Uint32Array(4)).join('-');
    p.history=current()?.history||[];
    p.drills=current()?.drills||{};
    if(persist([...profiles.filter(x=>x.id!==p.id),p])){
      refresh(p.id);status.textContent='Saved on this device.';
    }
  };
  remove.onclick=()=>{
    if(current() && confirm('Delete this profile and all its saved sets?') &&
       persist(profiles.filter(p=>p.id!==choose.value))){
      refresh('');status.textContent='Profile deleted.';
    }
  };
  function overlay(parent,a,b,match,reviewed) {
    add(parent,'p','White · selected movement. Green · '+(reviewed?'reviewed demonstration':'another repetition')+
      '. Lines show differences in the image plane. Mean playing-arm distance '+match.distance+' torso lengths.');
    if(match.shape_residual!=null){
      const info=add(parent,'details');
      add(info,'summary','Arm shape comparison');
      add(info,'p','Relative shape difference '+match.shape_residual+' after aligning size, position and rotation. Zero means the aligned joint patterns coincide. This is not a technique grade.');
    }
    const canvas=add(parent,'canvas');canvas.width=700;canvas.height=380;
    const ctx=canvas.getContext('2d');
    const slider=field(parent,'Aligned sample');
    Object.assign(slider,{type:'range',min:0,max:match.path.length-1,value:0});
    const clock=add(parent,'p');
    const play=add(parent,'button','Play comparison');
    const edges=[[5,6],[5,11],[6,12],[11,12],[5,7],[7,9],[6,8],[8,10],[11,13],[13,15],[12,14],[14,16],[0,5],[0,6]];
    const points=[...a,...b].flatMap(f=>f.joints.filter(Boolean));
    const scale=Math.min(96,174/Math.max(...points.map(p=>Math.abs(p[1]))),330/Math.max(...points.map(p=>Math.abs(p[0]))));
    const xy=p=>[350+p[0]*scale,190+p[1]*scale];
    function draw(){
      const [i,j]=match.path[Number(slider.value)];
      const x=a[i],y=b[j];
      clock.textContent=x.t.toFixed(2)+' s · '+y.t.toFixed(2)+' s · aligned by motion, not elapsed time';
      ctx.clearRect(0,0,700,380);
      const line=(u,v,color,w)=>{
        if(!u||!v)return;
        ctx.beginPath();ctx.moveTo(...xy(u));ctx.lineTo(...xy(v));
        ctx.strokeStyle=color;ctx.lineWidth=w;ctx.lineCap='round';ctx.stroke();
      };
      for(const [f,c] of [[x,'#edf5ff'],[y,'#53e4bc']]){
        for(const [u,v] of edges)line(f.joints[u],f.joints[v],c,6);
        for(const p of f.joints)if(p){ctx.fillStyle=c;ctx.beginPath();ctx.arc(...xy(p),5,0,Math.PI*2);ctx.fill();}
      }
      for(const k of [7,8,9,10,13,14])line(x.joints[k],y.joints[k],'#ffa466',2);
    }
    const stop=()=>{clearInterval(timer);timer=null;play.textContent='Play comparison';};
    slider.oninput=()=>{stop();draw();};
    play.onclick=()=>{
      if(timer){stop();return;}
      if(+slider.value===+slider.max)slider.value=0;
      draw();play.textContent='Pause';
      timer=setInterval(()=>{
        if(!canvas.isConnected||+slider.value>=+slider.max){stop();return;}
        slider.stepUp();draw();
      },200);
    };
    draw();
  }
  function renderPractice(){
    version++;clearInterval(timer);timer=null;
    root.replaceChildren();
    const report=data?.intelligence;
    root.hidden=!report?.shots?.length;
    if(root.hidden)return;
    const p=current();
    add(root,'h2','Personal practice');
    const link=add(root,'a',p?'Using '+p.alias+' · change profile':'Create a player profile to compare repetitions');
    link.href='#progress';
    if(!p)return;
    if(!report.shots.some(s=>s.arm===p.arm)){
      add(root,'p','No candidates for the saved playing arm. Check the profile or use a clearer recording.');return;
    }
    if(!report.view||report.view==='unknown'){
      add(root,'p','Choose a camera angle and analyse again to compare movements.');return;
    }
    const form=add(root,'div');
    const fields=add(form,'div');fields.className='grid';
    const hand=field(fields,'Stroke side',['forehand','backhand']);
    const stroke=field(fields,'Stroke',['drive','loop','smash','push','block','flick','serve','chop','lob']);
    const feed=field(fields,'Practice conditions',['steady','variable','serve','shadow']);
    const session=field(fields,'Session date');session.type='date';
    const now=new Date();
    session.value=new Date(now.getTime()-now.getTimezoneOffset()*60000).toISOString().slice(0,10);
    session.max=session.value;
    add(form,'p','Pick the same stroke from one player. The earliest selection is the comparison baseline. Use at least three repetitions to save timing and consistency.');
    const reps=add(form,'div');reps.className='grid';
    const boxes=report.shots.map(s=>{
      const box=check(reps,(data.calibration.mode==='solo_uncalibrated'?'Solo':s.player)+' · '+s.t.toFixed(2)+' s · '+s.arm+' arm');
      box.disabled=s.arm!==p.arm;
      return box;
    });
    const confirmSet=check(form,'I checked the player, stroke, camera and feed. Compare only like repetitions.');
    const submit=add(root,'button','Review repetitions');
    const out=add(root,'div');out.setAttribute('aria-live','polite');
    form.oninput=()=>{version++;clearInterval(timer);timer=null;out.replaceChildren();submit.disabled=false;};
    submit.onclick=async()=>{
      const ticket=++version;
      clearInterval(timer);timer=null;
      out.replaceChildren();
      const indices=boxes.flatMap((box,i)=>box.checked?[i]:[]);
      if(!indices.length||!confirmSet.checked||!session.value||!session.checkValidity()){
        add(out,'p','Select a movement, confirm the conditions and check the date.');return;
      }
      const {arm,level,style,grip,limited}=p;
      const context={arm,level,style,grip,limited,hand:hand.value,stroke:stroke.value,feed:feed.value};
      const key=JSON.stringify([context,report.view,p.equipment,data.calibration.mode,report.shots[indices[0]].player]);
      submit.disabled=true;
      try{
        const response=await fetch('/api/coach/'+data.job_id+'/practice',{method:'POST',
          headers:{'Content-Type':'application/json'},body:JSON.stringify({...context,indices,confirmed:true})});
        const r=await response.json();
        if(ticket!==version)return;
        if(!response.ok)throw Error(typeof r.detail==='string'?r.detail:'Check the selected movements.');
        add(out,'h3',r.count+' selected · '+report.view+' view');
        add(out,'p','Stroke and conditions are user-confirmed. All movement estimates use the camera plane.');
        if(r.unusual_duration?.length){
          add(out,'p','Check timing at '+r.unusual_duration.map(i=>report.shots[i].t.toFixed(2)+' s').join(', ')+'. Duration varied from your usual range in this set. Check the feed and movement boundaries before drawing conclusions.');
        }
        const previous=p.history.filter(x=>x.key===key && x.date<session.value && x.source!==r.source)
          .sort((a,b)=>b.date.localeCompare(a.date))[0];
        if(r.count>=3){
          add(out,'p',previous?'Changes since '+previous.date+' are descriptive. A shorter movement does not establish better technique.':'Your first comparable set can serve as a baseline.');
          const cards=add(out,'div');cards.className='metrics';
          for(const name of ['duration_s','recovery_s','peak_speed']){
            const value=r.stats[name];
            if(!value)continue;
            const card=add(cards,'div');card.className='metric';
            add(card,'small',metricName(name));add(card,'b',value.median);add(card,'em','Median · '+value.n+' movements');
          }
          const statsBox=add(out,'details');
          add(statsBox,'summary','All measurements and variability');
          add(statsBox,'p','SD is the standard deviation. A smaller value means less variation in this set.');
          for(const [name,s] of Object.entries(r.stats)){
            const old=previous?.stats[name];
            const delta=old?' · median change '+signed(s.median-old.median)+' · SD change '+signed(s.sd-old.sd):'';
            add(statsBox,'p',metricName(name)+' · median '+s.median+' · SD '+s.sd+' · n = '+s.n+delta);
          }
          if(!r.source||p.history.some(x=>x.source===r.source && x.key===key))add(out,'p','This recording is unavailable for a new baseline or has already been saved.');
          else {
            const keep=add(out,'button','Save practice set');
            keep.onclick=()=>{
              const row={date:session.value,key,stats:r.stats,count:r.count,source:r.source,
                label:[context.hand,context.stroke,context.feed,report.view].join(' · ')};
              if(persist(profiles.map(x=>x===p?{...x,history:[...x.history,row]}:x))){
                renderPractice();historyView();libraryView();add(root,'p','Saved to Progress.');
              }else add(out,'p',status.textContent);
            };
          }
        }
        const first=report.shots[indices[0]];
        const ref=r.reference;
        if(ref){
          const c=ref.correction;
          add(out,'h3',c.correction);add(out,'p',c.why);
          add(out,'p',metricName(c.metric+'_excursion')+' · observed '+c.observed_range+' · reviewed range '+c.reference_range.join(' – '));
          add(out,'p',c.drill+' · review '+c.review_id+' · '+c.source);
          const actual=data.world?.frames.filter(f=>f.t>=first.start && f.t<=first.end);
          if(ref.world && actual?.length>=3){
            add(out,'button','View matched 3D demonstration').onclick=()=>{
              const viewer=document.querySelector('#worldPoseViewer');
              viewer.dispatchEvent(new Event('clear-comparison'));
              for(const [target,report] of [['actual',{...data.world,frames:actual}],['reference',ref.world]]){
                viewer.dispatchEvent(new CustomEvent('rallysense-world-pose',{detail:{target,report}}));
              }
              location.hash='motion';
            };
          }
        }else{
          add(out,'p','No matching reviewed correction. Differences between repetitions are not technique faults.');
          if(r.practice){
            const note=add(out,'details');add(note,'summary','Optional practice idea · unreviewed');
            add(note,'p',r.practice.drill+' '+r.practice.exception);
          }
        }
        const comparisons=[...(ref?[ref]:[]),...r.comparisons];
        if(comparisons.length){
          const select=field(out,'Compare with',comparisons.map(c=>c===ref?'Reviewed demonstration':report.shots[c.index].t.toFixed(2)+' s'));
          const panel=add(out,'div');
          select.onchange=()=>{
            clearInterval(timer);timer=null;panel.replaceChildren();
            const c=comparisons[select.selectedIndex];
            overlay(panel,first.motion,c.reference||report.shots[c.index].motion,c,c===ref);
          };
          select.onchange();
        }
        if(r.comparisons.length<indices.length-1)add(out,'p','Some durations differed too much for time alignment.');
      }catch(e){if(ticket===version)add(out,'p',e.message);}
      finally{if(ticket===version)submit.disabled=false;}
    };
  }
  refresh(profiles.length===1?profiles[0].id:'');
  window.renderPracticeReport=result=>{
    data=result;
    const viewer=document.querySelector('#worldPoseViewer');
    const link=document.querySelector('#openWorld');
    link.hidden=!result.world?.frames?.length;
    link.onclick=()=>{
      viewer.dispatchEvent(new Event('clear-comparison'));
      viewer.dispatchEvent(new CustomEvent('rallysense-world-pose',{detail:{target:'actual',report:result.world}}));
    };
    renderPractice();
  };
})();
