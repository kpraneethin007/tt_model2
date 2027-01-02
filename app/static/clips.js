// Predictions describe table ends. Keep personal labels from older sessions unassigned.
const pointReasons = {
  insufficient_exchange:'Too few hits to identify a point',
  missing_incoming_bounce:'Incoming bounce not clear',
  incomplete_track:'Tracking stopped before the finish',
  ambiguous_hits:'Unclear who hit last',
  conflicting_bounces:'Conflicting bounce evidence',
  ambiguous_timing:'Unclear bounce timing',
  ambiguous_landing:'Unclear landing',
  missing_observations:'Missing ball observations',
  unresolved_return:'A return is still possible',
  unclear_ending:'No clear finish',
  double_bounce:'Two bounces on the receiving side',
  own_side_bounce:'Return landed on the hitter’s side',
  projected_exit:'Ball appeared to travel beyond the receiving end',
};
function tableEnds(corners) {
  const ends={near:'Near',far:'Far'};
  if (typeof corners!=='string') return ends;
  const points=corners.split(';').map(pair=>pair.split(',').map(Number));
  if (points.length!==4 || points.some(p=>p.length!==2 || !p.every(Number.isFinite))) return ends;
  const [x,y]=[0,1].map(i=>points[0][i]+points[1][i]-points[2][i]-points[3][i]);
  if (!x && !y) return ends;
  const [near,far]=Math.abs(x)>Math.abs(y)?
    (x<0?['Left','Right']:['Right','Left']):(y<0?['Top','Bottom']:['Bottom','Top']);
  return {near:near+' (near)',far:far+' (far)'};
}
function clipCandidates(data, duration) {
  const offset = data.preview_start ?? data.intelligence?.start ?? 0;
  const clips = [];
  function append(kind, start, end, title, point) {
    if (![start,end].every(Number.isFinite) || end < start || end < offset || start >= offset+duration) return;
    const finish = Math.min(duration, end-offset+.6);
    const begin = Math.max(0, finish-6, start-offset-.8);
    clips.push({id:[kind,start,end].join('/'), kind, title, begin, finish, point, ending:end-offset});
  }
  for (const r of data.rallies || []) {
    const unit=r.shots_estimate===1?' shot':' shots';
    append(r.length_group ?? (r.shots_estimate >= 5 ? 'long' : 'short'), r.start_t, r.end_t,
      'Rally '+r.index+' · ~'+r.shots_estimate+unit, r.point);
  }
  // Group overlapping movement windows from either player if ball tracking has gaps.
  const rallies = (data.rallies || []).slice().sort((a,b)=>a.start_t-b.start_t);
  const moves = (data.intelligence?.shots || []).slice().sort((a,b)=>a.start-b.start);
  let group, index=0, count=0;
  for (const m of moves) {
    if (!Number.isFinite(m.start) || !Number.isFinite(m.end) || m.end<m.start) continue;
    while (index<rallies.length && rallies[index].end_t<m.start-.5) index++;
    if (index<rallies.length && rallies[index].start_t<=m.end+.5) continue;
    if (group && m.start-group.end<.8 && m.end-group.start<=4.6) {
      group.end=Math.max(group.end,m.end);
    } else {
      if (group) append('motion',group.start,group.end,'Movement '+(++count));
      group={start:m.start,end:m.end};
    }
  }
  if (group) append('motion',group.start,group.end,'Movement '+(++count));
  return clips;
}

let disposeClips=()=>{};
function renderClips(data) {
  disposeClips();
  const root=document.getElementById('clipReview'), video=document.getElementById('annotatedVideo');
  root.replaceChildren();
  root.hidden=video.hidden || !!data.pose_only;
  if (root.hidden) return;
  const controller=new AbortController();
  let active=null, queue=[], timer;
  function stop() {
    if (video.ontimeupdate===check) {
      video.ontimeupdate=null;
      video.pause();
    }
    clearInterval(timer);
    active=null;
    queue=[];
  }
  disposeClips=()=>{stop();controller.abort();};
  const listen=(event,fn)=>video.addEventListener(event,fn,{signal:controller.signal});
  const offset=data.preview_start ?? data.intelligence?.start ?? 0;
  const key='rallysense.clips.v1/'+(data.intelligence?.recording || data.job_id)+'/'+offset+'/'+data.diagnostics?.frames;
  let labels={}, manual=[], persistent=true;
  try {
    const saved=JSON.parse(localStorage.getItem(key));
    if (saved && Array.isArray(saved.manual) && saved.labels) {
      labels=saved.labels;
      manual=saved.manual.filter(t=>Number.isFinite(t) && t>=0);
    }
  } catch {persistent=false;}
  function save() {
    try {localStorage.setItem(key,JSON.stringify({labels,manual}));}
    catch {persistent=false;}
  }
  function add(parent,tag,text) {
    const el=document.createElement(tag);
    el.textContent=text;
    parent.append(el);
    return el;
  }
  function button(parent,text,action) {
    const el=add(parent,'button',text);
    el.type='button';
    el.onclick=action;
    return el;
  }
  function time(t) {
    return Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
  }
  const head=add(root,'div','');
  head.className='clipBar';
  add(head,'h3','Point clips');
  const create=button(head,'+ Clip here',()=>{
    const t=Math.round(video.currentTime*100)/100;
    stop(); video.pause(); video.ontimeupdate=null;
    const existing=manual.find(mark=>Math.abs(mark-t)<1);
    const mark=existing??t;
    if (existing===undefined) manual.push(t);
    outcome='all'; category.value='manual';
    save(); draw();
    list.querySelector('[data-time="'+mark+'"]')?.scrollIntoView({block:'nearest'});
  });
  const ends=tableEnds(data.calibration?.corners);
  const totals=add(root,'div','');
  totals.className='clipTotals';
  totals.setAttribute('aria-live','polite');
  const hint=add(root,'small','');
  const filters=add(root,'div','');
  filters.className='clipBar';
  const player=add(filters,'select','');
  player.setAttribute('aria-label','Player end');
  add(player,'option',ends.near).value='near';
  add(player,'option',ends.far).value='far';
  player.onchange=()=>{stop();draw();};
  const tabs=add(filters,'div','');
  tabs.className='clipTabs';
  const category=add(filters,'select','');
  category.setAttribute('aria-label','Clip group');
  for (const [id,name] of Object.entries({points:'Point review',all:'All groups',saved:'★ Favorites',long:'Long · 5+ shots',
      short:'Short · 0–4 shots',motion:'Movement only',manual:'Added by me'})) {
    add(category,'option',name).value=id;
  }
  if (!data.rallies?.length) category.value='all';
  category.onchange=()=>{stop();draw();};
  let outcome='all', visible=[], candidates=[];
  const play=button(filters,'Play group',()=>{
    if (active) {stop(); draw(); return;}
    queue=visible.slice();
    next();
  });
  play.className='clipPlay';
  const status=add(root,'small','');
  status.setAttribute('aria-live','polite');
  const list=add(root,'div','');
  list.className='clipList';
  function check() {
    if (!active) return;
    if (video.ontimeupdate!==check) {stop();draw();return;}
    if (video.seeking) return;
    if (video.currentTime<active.begin-.1 || video.currentTime>active.finish+.45) {
      stop();draw();
    } else if (video.ended || video.currentTime>=active.finish-.015) next();
  }
  function next() {
    if (!queue.length) {stop(); draw(); return;}
    active=queue.shift();
    const current=active;
    video.ontimeupdate=check;
    video.playbackRate=1;
    video.currentTime=active.begin;
    clearInterval(timer);
    timer=setInterval(check,50);
    draw();
    video.play().catch(()=>{
      if (active!==current) return;
      stop();draw();status.textContent='Could not start playback. Check the video preview.';
    });
  }
  listen('ended',check);
  function draw() {
    const ready=Number.isFinite(video.duration) && video.duration>0;
    create.disabled=!ready;
    hint.textContent='Won and Lost count confirmed points for the selected end. Ends stay fixed when players switch. '+
      (persistent?'Saved in this browser.':'Storage unavailable. Labels last for this review only.');
    const extra=manual.filter(t=>t<=video.duration+.01).map(t=>({
      id:'manual/'+t,kind:'manual',title:'My clip',t,ending:t,begin:Math.max(0,t-5),finish:Math.min(video.duration,t+1)
    }));
    const all=candidates.concat(extra);
    function confirmed(c) {
      const w=labels[c.id]?.winner;
      return w==='near'||w==='far';
    }
    function result(c) {
      const label=labels[c.id];
      if (confirmed(c)) return label.winner===player.value?'won':'lost';
      if (label?.winner==='skip') return 'skip';
      if (c.kind==='motion' && !label?.result) return 'motion';
      if (!label?.winner && !label?.result && c.point?.status==='estimated' &&
          ['near','far'].includes(c.point.winner)) return 'estimated';
      return 'unknown';
    }
    const reviewed=all.filter(confirmed);
    const near=reviewed.filter(c=>labels[c.id].winner==='near').length;
    totals.replaceChildren();
    add(totals,'strong',reviewed.length?'Confirmed points · '+reviewed.length:'No confirmed points');
    if (reviewed.length) {
      add(totals,'span',ends.near+' · '+near+' won / '+(reviewed.length-near)+' lost');
      add(totals,'span',ends.far+' · '+(reviewed.length-near)+' won / '+near+' lost');
    }
    const group=all.filter(c=>category.value==='all' ||
      (category.value==='points' && result(c)!=='motion') ||
      (category.value==='saved'?labels[c.id]?.saved:c.kind===category.value)).sort((a,b)=>a.finish-b.finish);
    const match=(c,filter)=>filter==='all'||result(c)===filter;
    tabs.replaceChildren();
    for (const [id,title] of Object.entries({all:'All',won:'Won',lost:'Lost',unknown:'Unreviewed',estimated:'Estimates',skip:'No point'})) {
      if ((id==='estimated'||id==='skip') && outcome!==id && !group.some(c=>match(c,id))) continue;
      const tab=button(tabs,title+' '+group.filter(c=>match(c,id)).length,()=>{
        stop();outcome=id;draw();
      });
      tab.setAttribute('aria-pressed',String(outcome===id));
    }
    visible=group.filter(c=>match(c,outcome));
    play.textContent=active?'Stop clips':'Play group';
    play.disabled=!visible.length;
    status.textContent=active?active.title+' · '+time(offset+active.begin)+' – '+time(offset+active.finish):
      !ready?'Waiting for video…':visible.length?'Select a clip or play the group.':
      !group.length && category.value==='all'?'No clips detected. Add a clip from the video.':'No matching clips. Try another filter.';
    list.replaceChildren();
    for (const c of visible) {
      const row=add(list,'div','');
      row.className='clipBar';
      if (c.t!==undefined) row.dataset.time=c.t;
      const label=labels[c.id]||{};
      const replay=button(row,'▶  '+c.title,()=>{queue=[c];next();});
      replay.setAttribute('aria-current',String(c===active || c.id===active?.id));
      add(replay,'small',time(offset+c.begin)+' – '+time(offset+c.finish)+' · '+(c.finish-c.begin).toFixed(1)+' s');
      const actions=add(row,'div','');
      const value=result(c);
      if (confirmed(c)) {
        add(replay,'small','Reviewed · '+(value==='won'?'Won':'Lost')+' · '+ends[label.winner]+' won');
      } else if (value==='skip') {
        add(replay,'small','No point · excluded');
      } else if (value==='estimated') {
        add(replay,'small','Estimated · '+(c.point.winner===player.value?'Won':'Lost')+' · '+
          (pointReasons[c.point.reason] || 'Check the ending'));
      } else if (value==='motion') {
        add(replay,'small','Movement only · pause at a finish and use + Clip here');
      } else if (label.result && label.result!=='unknown') {
        add(replay,'small','Earlier personal tag · '+label.result+' · Select the player to assign it');
      } else {
        add(replay,'small','Unreviewed · '+(!c.point?.winner && pointReasons[c.point?.reason] || 'Check the ending'));
      }
      function update(value) {
        stop();
        labels[c.id]={...label,...value};
        save();draw();
      }
      if (value!=='motion') {
        for (const [id,name] of [['won','Won'],['lost','Lost']]) {
          const opposite=player.value==='near'?'far':'near';
          const winner=id==='won'?player.value:opposite;
          const tag=button(actions,name,()=>{
            const duplicate=reviewed.find(other=>other.id!==c.id && Math.abs(other.ending-c.ending)<1);
            if (duplicate) {
              status.textContent='Already scored near '+time(offset+duplicate.ending)+'. Clear the earlier result first.';
              return;
            }
            update({winner,result:null});
          });
          tag.title=ends[winner]+' won';
          tag.setAttribute('aria-pressed',String(label.winner===winner));
        }
        if (value!=='skip') button(actions,'No point',()=>update({winner:'skip',result:null}));
        if (c.point?.winner) {
          const override=!!(label.winner || label.result);
          button(actions,override?'Reset estimate':'Unsure',()=>update({winner:override?null:'unknown',result:null}));
        } else if (label.winner || label.result) {
          button(actions,'Clear',()=>update({winner:null,result:null}));
        }
        if (c.finish<video.duration-.1) {
          button(actions,'+3s',()=>{
            queue=[{...c,begin:Math.max(c.begin,c.finish-1),finish:Math.min(video.duration,c.finish+3)}];
            next();
          }).title='Watch beyond the tracked ending';
        }
      }
      const star=button(actions,label.saved?'★':'☆',()=>update({saved:!label.saved}));
      star.setAttribute('aria-label','Favorite '+c.title);
      star.setAttribute('aria-pressed',String(!!label.saved));
      if (c.t!==undefined) {
        button(actions,'×',()=>{
          stop();manual=manual.filter(t=>t!==c.t);delete labels[c.id];save();draw();
        }).setAttribute('aria-label','Remove my clip');
      }
    }
    const selected=list.querySelector('[aria-current=true]');
    if (selected) {
      const y=selected.getBoundingClientRect().top-list.getBoundingClientRect().top;
      if (y<0 || y+selected.offsetHeight>list.clientHeight) list.scrollTop+=y;
      if (video.getBoundingClientRect().top<0) video.scrollIntoView({block:'start'});
    }
  }
  function load() {
    candidates=clipCandidates(data,video.duration);
    draw();
  }
  listen('loadedmetadata',load);
  if (video.readyState) load(); else draw();
}
