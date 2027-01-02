// Predictions describe table ends. Keep personal labels from older sessions unassigned.
const pointReasons = {
  double_bounce:'Two bounces on the receiving side',
  own_side_bounce:'Return landed on the hitter’s side',
  projected_exit:'Ball appeared to travel beyond the receiving end',
};
function clipCandidates(data, duration) {
  const offset = data.preview_start ?? data.intelligence?.start ?? 0;
  const clips = [];
  function append(kind, start, end, title, point) {
    if (![start,end].every(Number.isFinite) || end < start || end < offset || start >= offset+duration) return;
    const finish = Math.min(duration, end-offset+.6);
    const begin = Math.max(0, finish-6, start-offset-.8);
    clips.push({id:[kind,start,end].join('/'), kind, title, begin, finish, point});
  }
  for (const r of data.rallies || []) {
    append(r.length_group ?? (r.shots_estimate >= 5 ? 'long' : 'short'), r.start_t, r.end_t,
      'Rally '+r.index+' · ~'+r.shots_estimate+' shots', r.point);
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
    if (!manual.includes(t)) manual.push(t);
    outcome='all'; category.value='manual';
    save(); draw();
    list.querySelector('[data-time="'+t+'"]')?.scrollIntoView({block:'nearest'});
  });
  const hint=add(root,'small','');
  const filters=add(root,'div','');
  filters.className='clipBar';
  const player=add(filters,'select','');
  player.setAttribute('aria-label','Player end');
  add(player,'option','Near player').value='near';
  add(player,'option','Far player').value='far';
  player.onchange=()=>{stop();draw();};
  const tabs=add(filters,'div','');
  tabs.className='clipTabs';
  const category=add(filters,'select','');
  category.setAttribute('aria-label','Clip group');
  for (const [id,name] of Object.entries({all:'All groups',saved:'★ Favorites',long:'Long · 5+ shots',
      short:'Short · 0–4 shots',motion:'Movement only',manual:'Added by me'})) {
    add(category,'option',name).value=id;
  }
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
    hint.textContent='Won and Lost follow the selected table end. Check estimates before scoring. Choose Won or Lost to confirm or correct. '+
      (persistent?'Labels stay in this browser.':'Storage unavailable. Labels last for this review only.');
    const extra=manual.filter(t=>t<=video.duration+.01).map(t=>({
      id:'manual/'+t,kind:'manual',title:'My clip',t,begin:Math.max(0,t-5),finish:Math.min(video.duration,t+1)
    }));
    const group=candidates.concat(extra).filter(c=>category.value==='all' ||
      (category.value==='saved'?labels[c.id]?.saved:c.kind===category.value)).sort((a,b)=>a.finish-b.finish);
    function result(c) {
      const label=labels[c.id];
      if (label?.result) return 'unknown'; // Older tags have no player identity.
      const winner=label?.winner ?? c.point?.winner;
      if (winner!=='near' && winner!=='far') return 'unknown';
      return winner===player.value?'won':'lost';
    }
    const match=(c,filter)=>filter==='all'||result(c)===filter;
    tabs.replaceChildren();
    for (const [id,title] of Object.entries({all:'All',won:'Won',lost:'Lost',unknown:'Unreviewed'})) {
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
      const reviewed=label.winner==='near'||label.winner==='far';
      const verdict=value==='won'?'Won':'Lost';
      if (value!=='unknown') {
        add(replay,'small',reviewed?'Reviewed · '+verdict:
          'Estimated · '+verdict+' · '+(pointReasons[c.point.reason] || 'Check the ending'));
      } else if (label.result && label.result!=='unknown') {
        add(replay,'small','Earlier personal tag · '+label.result+' · Select the player to assign it');
      } else if (c.point) {
        add(replay,'small','Unreviewed · Check the ending');
      }
      function update(value) {
        stop();
        labels[c.id]={...label,...value};
        save();draw();
      }
      for (const [id,name] of [['won','Won'],['lost','Lost']]) {
        const opposite=player.value==='near'?'far':'near';
        const winner=id==='won'?player.value:opposite;
        const tag=button(actions,name,()=>update({winner:label.winner===winner?'unknown':winner,result:null}));
        tag.setAttribute('aria-pressed',String(label.winner===winner));
      }
      if (c.point?.winner) {
        const override=!!(label.winner || label.result);
        button(actions,override?'Reset estimate':'Unsure',()=>update({winner:override?null:'unknown',result:null}));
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
