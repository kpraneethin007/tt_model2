/* Court replay stays in the calibration image. The editable arc is an
   illustration in that plane, never an estimate of ball depth or spin. */
const CourtReplay=(()=>{
  const plus=(p,d)=>[p[0]+d[0],p[1]+d[1]];
  const mix=(a,b,t)=>a.map((x,k)=>x+(b[k]-x)*t);
  function rotate(p,q,angle){
    const x=p[0]-q[0],y=p[1]-q[1],c=Math.cos(angle),s=Math.sin(angle);
    return [q[0]+c*x-s*y,q[1]+s*x+c*y,...p.slice(2)];
  }
  function change(row,arm,angle){
    const [s,e,w]=arm==='right'?[6,8,10]:[5,7,9];
    if(!row?.xy[s]||!row.xy[e]||!row.xy[w])return null;
    // Two rigid in-plane rotations preserve projected forearm and upper arm lengths.
    function move(points){
      const copy=points.slice();
      if(!points[s]||!points[e]||!points[w])return copy;
      copy[e]=rotate(points[e],points[s],angle*.38);
      copy[w]=rotate(rotate(points[w],points[s],angle*.38),copy[e],angle*.62);
      return copy;
    }
    const out={...row,xy:move(row.xy)};
    if(row.racket?.arm===arm){
      const head=rotate(rotate(row.racket.head,row.xy[s],angle*.38),out.xy[e],angle*.62);
      out.racket={arm,head};
    }
    if(row.joints){
      const hint={...row.avatar};
      const full=row.joints.map((p,k)=>p||hint[k]||null);
      if(![s,e,w].every(k=>full[k]))delete out.joints;
      else{
        const moved=move(full);
        out.joints=row.joints.map((p,k)=>p?moved[k]:null);
        for(const k of [e,w])if(!row.joints[k])hint[k]=moved[k];
        const finger=arm+'Index';
        if(hint[finger])hint[finger]=rotate(rotate(hint[finger],full[s],angle*.38),moved[e],angle*.62);
        out.avatar=hint;
      }
    }
    return out;
  }

  function proposal(court,side,arm,contact,degrees,target,lift,flight){
    const row=coachingNearest(court.players[side],contact,.08);
    const sign=court.middle[side==='near'?1:0][0]>=court.middle[side==='near'?0:1][0]?-1:1;
    const angle=degrees*Math.PI/180*sign;
    const changed=change(row,arm,angle);
    if(!changed)return null;
    const wrist=changed.xy[arm==='right'?10:9];
    const end=court.targets[side][target];
    const origin=changed.racket?.arm===arm?changed.racket.head:plus(wrist,[-sign*row.size*.19,-row.size*.12]);
    const netTop=Math.min(...court.net.map(p=>p[1]))-row.size*.32;
    const height=Math.max(0,(origin[1]+end[1])/2-netTop)+row.size*lift;
    const path=t=>{
      const p=mix(origin,end,t);
      p[1]-=4*t*(1-t)*height;
      return p;
    };
    return {side,arm,contact,flight,end,origin,path,adjust(current){
      const dt=current.t-contact;
      const k=Math.max(0,1-Math.abs(dt)/(dt<0?.28:.4));
      return k?change(current,arm,angle*k*k*(3-2*k))||current:current;
    }};
  }

  function line(ctx,a,b,color,width){
    if(!a||!b)return;
    ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);
    ctx.strokeStyle=color;ctx.lineCap='round';ctx.lineWidth=width;ctx.stroke();
  }
  function ellipse(ctx,p,a,b,fill){
    ctx.fillStyle=fill;ctx.beginPath();ctx.ellipse(...p,a,b,0,0,Math.PI*2);ctx.fill();
  }
  function polygon(ctx,points,color){
    ctx.beginPath();points.forEach(p=>ctx.lineTo(...p));ctx.closePath();ctx.fillStyle=color;ctx.fill();
  }
  function table(ctx,court,size){
    const corners=court.corners;
    const lift=p=>plus(p,[0,-size*.32]);
    const drop=p=>plus(p,[0,size*.025]);
    const floor=p=>plus(p,[0,size*1.49]);
    polygon(ctx,corners.map(floor),'#183b4620');
    for(const p of corners){
      const a=mix(p,mix(corners[0],corners[2],.5),.11);
      const base=floor(a);
      ellipse(ctx,base,size*.22,size*.045,'#243d4933');
      line(ctx,a,base,'#233e4b',size*.077);
      line(ctx,base,plus(base,[size*.075,0]),'#142937',size*.063);
    }
    for(let i=0;i<4;i++){
      const a=corners[i],b=corners[(i+1)%4];
      line(ctx,drop(a),drop(b),'#153d52',size*.066);
    }
    polygon(ctx,corners,'#116988');
    for(let i=0;i<4;i++)line(ctx,corners[i],corners[(i+1)%4],'#f5ffff',size*.021);
    line(ctx,...court.middle,'#acdfe8',size*.013);
    const [a,b]=court.net;
    polygon(ctx,[a,b,lift(b),lift(a)],'#102b3ccc');
    for(let k=0;k<32;k++){
      const q=mix(a,b,k/32);
      line(ctx,q,lift(q),'#a1c6d244',size*.005);
    }
    for(const q of [a,b])line(ctx,q,lift(q),'#142d3c',size*.044);
    line(ctx,lift(a),lift(b),'#f2fafa',size*.021);
  }

  // Pure image-plane silhouettes remain available when no depth model is installed.
  function silhouette(ctx,row,color){
    const p=row.xy,s=row.size;
    const segments=[[11,13,.36],[12,14,.36],[13,15,.22],[14,16,.22],
                    [5,7,.23],[6,8,.23],[7,9,.17],[8,10,.17]];
    for(const [a,b,r] of segments.slice(0,4))line(ctx,p[a],p[b],'#374e62',r*s);
    polygon(ctx,[p[5],p[6],p[12],p[11]],color);
    line(ctx,p[5],p[6],color,.34*s);
    line(ctx,p[11],p[12],'#23394a',.38*s);
    if(p[0]){
      line(ctx,p[0],mix(p[5],p[6],.5),'#8198a9',.18*s);
      ellipse(ctx,p[0],s*.19,s*.24,'#a3b6c4');
    }
    for(const [a,b,r] of segments.slice(4))line(ctx,p[a],p[b],a<7?color:'#839baa',r*s);
  }

  function actor(ctx,row,side,cache){
    body(ctx,row,side,cache);
    if(!row.racket)return;
    const {arm,head}=row.racket,wrist=row.xy[arm==='right'?10:9];
    if(!wrist)return;
    line(ctx,wrist,head,'#382c31',row.size*.053);
    ellipse(ctx,head,row.size*.12,row.size*.14,'#fff1dc');
    ellipse(ctx,head,row.size*.103,row.size*.123,'#bd3242');
  }

  function body(ctx,row,side,cache){
    const color=side==='near'?[68,70,162]:[14,135,147];
    const feet=[row.xy[15],row.xy[16]].filter(Boolean);
    for(const q of feet)ellipse(ctx,plus(q,[0,row.size*.1]),row.size*.27,row.size*.056,'#19344a30');
    if(!row.joints){
      silhouette(ctx,row,'rgb('+color.join(',')+')');
      return;
    }
    let layer=cache.get(row);
    if(!layer){
      layer=document.createElement('canvas');
      layer.width=layer.height=500;
      Athlete.render(layer.getContext('2d',{willReadFrequently:true}),row,
        q=>[250+q[0]*198,250+q[1]*198,q[2]*198],{sport:true,layer:true,jersey:color});
      if(cache.size>=12)cache.delete(cache.keys().next().value);
      cache.set(row,layer);
    }
    const r=250*row.scale/198;
    ctx.drawImage(layer,row.hip[0]-r,row.hip[1]-r,2*r,2*r);
  }

  function render(canvas,court,t,plan,cache){
    const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
    const scale=Math.min(w/court.width,h/court.height);
    ctx.setTransform(1,0,0,1,0,0);
    const gradient=ctx.createLinearGradient(0,0,0,h);
    gradient.addColorStop(0,'#ecf3f6');gradient.addColorStop(1,'#c6d7df');
    ctx.fillStyle=gradient;ctx.fillRect(0,0,w,h);
    ctx.setTransform(scale,0,0,scale,(w-court.width*scale)/2,(h-court.height*scale)/2);
    const rows=[];
    for(const side of ['near','far']){
      const orig=coachingNearest(court.players[side],t,Math.max(.071,.55/court.fps));
      if(orig)rows.push({side,row:plan?.side===side?plan.adjust(orig):orig});
    }
    const size=court.torso;
    const midY=(court.middle[0][1]+court.middle[1][1])/2;
    rows.sort((a,b)=>a.row.hip[1]-b.row.hip[1]);
    const sideView=Math.abs(court.middle[0][0]-court.middle[1][0])>
      1.5*Math.abs(court.middle[0][1]-court.middle[1][1]);
    const behind=r=>!sideView&&r.row.hip[1]<midY;
    for(const r of rows.filter(behind))actor(ctx,r.row,r.side,cache);
    table(ctx,court,size);
    for(const r of rows.filter(r=>!behind(r)))actor(ctx,r.row,r.side,cache);

    const color=plan?'#008165':'#eb601c';
    const marker=(q,fill)=>{
      ellipse(ctx,q,size*.076,size*.076,'#fff');
      ellipse(ctx,q,size*.059,size*.059,fill);
    };
    const current=Math.round((t-court.start)*court.fps);
    const actual=court.ball.get(current);
    if(!plan||t<plan.contact){
      for(let i=current-8;i<=current;i++){
        const a=court.ball.get(i-1),b=court.ball.get(i);
        if(a&&b)line(ctx,a,b,'#ee6936b0',size*.029);
      }
      if(actual)marker(actual,'#eb601c');
    }
    if(plan){
      const u=(t-plan.contact)/plan.flight;
      ctx.setLineDash([size*.06,size*.04]);
      ctx.beginPath();
      for(let i=0;i<=48;i++)ctx.lineTo(...plan.path(i/48));
      ctx.lineWidth=size*.024;ctx.strokeStyle=color;ctx.stroke();ctx.setLineDash([]);
      ellipse(ctx,plan.end,size*.19,size*.076,'#99ffcf99');
      ellipse(ctx,plan.end,size*.095,size*.042,'#00b884');
      if(u>=0&&u<=1)marker(plan.path(u),color);
    }
    return rows.map(r=>r.side+(r.row.joints?' · 3D':' · 2D')).join(' / ')||'No player sample';
  }
  function project(point,H){
    if(!H)return null;
    const [x,y,w]=H.map(([a,b,c])=>a*point[0]+b*point[1]+c);
    return Math.abs(w)>1e-8&&[x,y,w].every(Number.isFinite)?[x/w,y/w]:null;
  }
  return {render,proposal,change,project};
})();

let disposeCourt=()=>{};
function renderCourt(data){
  disposeCourt();
  const root=document.getElementById('courtReplay'),video=document.getElementById('annotatedVideo');
  root.replaceChildren();
  root.hidden=!data.court;
  if(root.hidden)return;
  const court={...data.court,ball:new Map()};
  const rackets=new Map();
  for(const r of data.intelligence?.rackets||[]){
    if(r.center?.length!==2||!r.center.every(Number.isFinite))continue;
    const key=r.player+':'+r.frame;
    rackets.set(key,rackets.has(key)?null:{head:r.center,arm:r.arm});
  }
  court.players={};
  for(const [side,rows] of Object.entries(data.court.players)){
    court.players[side]=rows.map(row=>({...row,racket:rackets.get(side+':'+row.frame)??row.racket}));
  }
  const startFrame=Math.round(court.start*court.fps);
  for(const b of data.trajectory||[]){
    if(b.interpolated===false&&Number.isFinite(b.x)&&Number.isFinite(b.y))
      court.ball.set(b.frame-startFrame,[b.x,b.y]);
  }
  const add=(parent,tag,text)=>{
    const el=document.createElement(tag);
    if(text!==undefined)el.textContent=text;
    if(tag==='button')el.type='button';
    parent.append(el);return el;
  };
  const events=new AbortController();
  let animation,plan=null,contact=null,frame=0,last=-1;
  disposeCourt=()=>{events.abort();cancelAnimationFrame(animation);};
  const header=add(root,'div');header.className='section-head';
  add(header,'h2','Rally comparison');
  const clock=add(header,'b');
  const stages=add(root,'div');stages.className='rallyStages';
  function stage(name){
    const box=add(stages,'div');
    add(box,'h3',name);
    const c=add(box,'canvas');c.width=1360;
    c.height=Math.round(1360*Math.max(.39,Math.min(1.3,court.height/court.width)));
    c.setAttribute('aria-label',name);
    return c;
  }
  const observed=stage('Recorded movement'),alternative=stage('Proposed movement · what if');
  const cache=new Map();
  const status=add(root,'p');status.className='hint';
  const slider=add(root,'input');Object.assign(slider,{type:'range',min:0,max:court.frames-1,step:1,value:0});
  slider.setAttribute('aria-label','Rally frame');
  const buttons=add(root,'div');buttons.className='viewButtons';
  const play=add(buttons,'button','Play ¼ speed');
  const previous=add(buttons,'button','−1 frame'),next=add(buttons,'button','+1 frame');
  const set=add(buttons,'button','Set contact here');
  const reset=add(buttons,'button','Reset');
  const options=add(root,'div');options.className='courtSettings';
  function choice(label,items){
    const select=add(add(options,'label',label),'select');
    for(const [value,name] of items)add(select,'option',name).value=value;
    return select;
  }
  const player=choice('Player',[['near','Near · violet'],['far','Far · teal']]);
  const arm=choice('Playing arm',[['right','Right'],['left','Left']]);
  const target=choice('Landing target',['Short left','Short centre','Short right','Deep left','Deep centre','Deep right'].map((label,i)=>[i,label]));
  target.value='4';
  function range(name,min,max,value,step){
    const label=add(options,'label',name+' ');
    const number=add(label,'output'),input=add(label,'input');
    Object.assign(input,{type:'range',min,max,step,value});
    input.setAttribute('aria-label',name);
    const refresh=()=>{number.value=input.value;};
    input.addEventListener('input',refresh);refresh();
    return input;
  }
  const angle=range('Arm lift (°)',-30,30,12,1);
  const lift=range('Arc height',0,1,.4,.05);
  const duration=range('Time to target (s)',.2,.8,.5,.05);
  const message=add(root,'p');message.setAttribute('role','status');
  const note=add(root,'details');add(note,'summary','How to compare shots');
  add(note,'p','Pause on a possible strike, choose the player and arm, then set contact. Adjust the arm position and opposite-court target separately. The green arc starts near the paddle or wrist. It illustrates a chosen target. Spin, contact and landing remain uncertain. The opponent follows the original recording in both views.');
  add(note,'p','Orange shows ball candidates in the calibrated image. Missing and interpolated samples are omitted. Players are assigned by table end. Check identities and timing against the video. Red marks an estimated paddle centre. The net height, paddle shape, clothing and obscured body parts are illustrative.');
  const original=new Map(court.ball),edited=new Set();
  const editor=add(root,'details');
  editor.hidden=video.hidden;
  add(editor,'summary','Mark a missed ball');
  const help=add(editor,'p','Tap the visible ball on the paused frame. Changes last only in this replay.');
  const screen=add(editor,'canvas');
  screen.style.cursor='crosshair';
  screen.setAttribute('aria-label','Mark visible ball');
  const undo=add(editor,'button','Restore this frame');
  function refresh(){
    if(!editor.open)return;
    screen.hidden=!video.paused||video.seeking||video.readyState<2;
    undo.disabled=!edited.has(frame);
    if(screen.hidden)return;
    screen.width=video.videoWidth;screen.height=video.videoHeight;
    screen.getContext('2d').drawImage(video,0,0);
    help.textContent=court.maps&&!court.maps[frame]?'Camera alignment missing for this frame.':
      'Tap the visible ball on the paused frame. Changes last only in this replay.';
  }
  editor.ontoggle=()=>{if(editor.open){video.pause();seek(frame);refresh();}};
  for(const name of ['seeked','play','pause','loadeddata','seeking'])listen(name,refresh);
  screen.onclick=e=>{
    if(!video.paused||video.seeking||screen.hidden)return;
    const r=screen.getBoundingClientRect();
    const p=[(e.clientX-r.left)*court.width/r.width,(e.clientY-r.top)*court.height/r.height];
    const q=court.maps?CourtReplay.project(p,court.maps[frame]):p;
    if(!q)return;
    court.ball.set(frame,q);edited.add(frame);undo.disabled=false;draw(true);
  };
  undo.onclick=()=>{
    if(original.has(frame))court.ball.set(frame,original.get(frame));else court.ball.delete(frame);
    edited.delete(frame);undo.disabled=true;draw(true);
  };
  const at=()=>court.start+frame/court.fps;
  function draw(force=false){
    if(!force&&last===frame)return;
    last=frame;slider.value=frame;
    clock.textContent=at().toFixed(2)+' s';
    const labels=CourtReplay.render(observed,court,at(),null,cache);
    CourtReplay.render(alternative,court,at(),plan,cache);
    status.textContent=labels+' · '+(edited.has(frame)?'Manual ball mark':court.ball.has(frame)?data.ballLabel||'Ball candidate':'Ball unavailable');
  }
  function update(){
    plan=contact===null?null:CourtReplay.proposal(court,player.value,arm.value,contact,+angle.value,+target.value,+lift.value,+duration.value);
    message.textContent=contact===null?'Pause at a strike and select “Set contact here” to try a different movement and shot.':
      plan?'Selected time '+contact.toFixed(2)+' s · Green is a hypothetical path. The target is independent of arm lift.':
        'The selected arm is unclear here. Check the player, arm or nearby frames.';
    draw(true);
  }
  function seek(i){
    video.pause();video.ontimeupdate=null;
    frame=Math.max(0,Math.min(court.frames-1,i));
    if(!video.hidden&&video.readyState)video.currentTime=frame/court.fps;
    draw();
  }
  function sync(){
    frame=Math.max(0,Math.min(court.frames-1,Math.round(video.currentTime*court.fps)));
    draw();
  }
  function loop(){
    sync();
    if(!video.paused)animation=requestAnimationFrame(loop);
  }
  function listen(name,fn){video.addEventListener(name,fn,{signal:events.signal});}
  listen('play',()=>{cancelAnimationFrame(animation);play.textContent='Pause';loop();});
  listen('pause',()=>{cancelAnimationFrame(animation);play.textContent='Play ¼ speed';});
  listen('seeked',sync);
  play.onclick=()=>{
    if(!video.paused){video.pause();return;}
    video.ontimeupdate=null;
    if(frame>=court.frames-1)seek(0);
    video.playbackRate=.25;
    video.play().catch(()=>{message.textContent='Video unavailable. Use the frame slider.';});
  };
  play.disabled=video.hidden;
  previous.onclick=()=>seek(frame-1);
  next.onclick=()=>seek(frame+1);
  slider.oninput=()=>seek(+slider.value);
  set.onclick=()=>{video.pause();contact=at();update();};
  reset.onclick=()=>{contact=null;plan=null;update();};
  options.oninput=update;
  if(data.example){
    contact=data.example.time;
    frame=Math.round((contact-court.start)*court.fps);
    const start=()=>seek(frame);
    if(video.readyState)start();else listen('loadedmetadata',start);
  }
  update();
}
