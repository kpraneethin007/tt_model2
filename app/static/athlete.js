/* Original procedural mannequin. Orthographic software rasterization keeps the
   viewer local, including on machines without a WebGL context. Coordinates
   are hip-relative XYZ, +Y down, +Z away from the viewer. */
const Athlete = (() => {
  const add=(a,b,t=1)=>[a[0]+b[0]*t,a[1]+b[1]*t,a[2]+b[2]*t];
  const sub=(a,b)=>add(a,b,-1);
  const mix=(a,b,t=.5)=>add(a,sub(b,a),t);
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const length=a=>Math.sqrt(dot(a,a));
  const unit=(v,fallback=[1,0,0])=>{
    const n=length(v);
    return n<1e-6?fallback:[v[0]/n,v[1]/n,v[2]/n];
  };
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
  const down=[0,1,0];
  const perpendicular=(axis,hint)=>{
    const v=add(hint,axis,-dot(axis,hint));
    return length(v)>.001?unit(v):unit(cross(axis,Math.abs(axis[1])<.9?down:[1,0,0]));
  };
  const valid=q=>Array.isArray(q)&&q.length===3&&q.every(v=>Number.isFinite(v)&&Math.abs(v)<3);

  // Symmetric display filter for high-rate exports. Do not fill absent
  // samples, modify original joints, or smooth across discontinuities.
  function soften(frames,f,hints){
    const at=frames.indexOf(f);
    if(at<1||at>=frames.length-1)return f;
    const a=frames[at-1],b=frames[at+1];
    if(f.t-a.t>.055||b.t-f.t>.055)return f;
    const point=(row,k)=>row.joints[k]||(hints?row.avatar?.[k]:null);
    function filtered(q,k){
      const u=point(a,k),v=point(b,k);
      if(![u,q,v].every(valid))return q;
      const mid=mix(u,v);
      return mix(q,mid,length(sub(mid,q))>.13&&length(sub(u,v))<.16?.88:.5);
    }
    const avatar={};
    if(hints)for(const k of [...f.joints.keys(),'leftToe','rightToe','leftIndex','rightIndex']){
      if(valid(f.avatar?.[k]))avatar[k]=filtered(f.avatar[k],k);
    }
    return {...f,avatar,joints:f.joints.map(filtered)};
  }

  // A loft is a sequence of elliptical cross sections. Each row gives axial
  // position, half-width, half-depth, depth offset and optional material.
  function sculpt(frame,emit,useHints) {
    const hint=k=>useHints&&valid(frame.avatar?.[k])?frame.avatar[k]:null;
    const j=frame.joints.map((p,i)=>p||hint(i));
    if(![5,6,11,12].every(k=>j[k]))return [];
    const top=mix(j[5],j[6]),hip=mix(j[11],j[12]);
    const spine=unit(sub(hip,top),down);
    const across=perpendicular(spine,sub(j[6],j[5]));
    const pelvis=perpendicular(spine,sub(j[12],j[11]));
    const front=unit(cross(across,spine));
    const scale=clamp(length(sub(top,hip))/.475,.82,1.18);
    const move=(a,v,x)=>add(a,v,x*scale);
    const feet=[];
    function loft(a,b,width,profile,material=0,twist=width,segments=24) {
      const axis=unit(sub(b,a),down);
      const rings=profile.map(([t,w,h=w,shift=0,paint=material])=>{
        const x=perpendicular(axis,mix(width,twist,clamp(t,0,1)));
        const z=cross(x,axis);
        const center=move(mix(a,b,t),z,shift);
        const ring=[];
        for(let k=0;k<segments;k++){
          const angle=k*2*Math.PI/segments;
          ring.push(move(move(center,x,w*Math.cos(angle)),z,h*Math.sin(angle)));
        }
        return {ring,paint};
      });
      emit(rings);
    }
    function oval(center,axis,x,w,h,d,paint=0){
      const profile=[];
      for(let k=0;k<=10;k++){
        const t=Math.PI*k/10;
        profile.push([(1-Math.cos(t))/2,w*Math.sin(t),d*Math.sin(t)]);
      }
      loft(move(center,axis,-h),move(center,axis,h),x,profile,paint,x,16);
    }
    const sw=clamp(length(sub(j[5],j[6]))/(2*scale),.135,.21);
    const hw=clamp(length(sub(j[11],j[12]))/(2*scale),.068,.113);
    // Trapezius, chest, rib cage, waist and pelvis, allowing independent hip yaw.
    loft(top,hip,across,[
      [-.16,0,0],[-.13,.06,.05],[-.095,sw*.65,.073],[-.06,sw*.91,.083],
      [0,sw+.017,.097],[.08,sw+.012,.109,.005],[.18,sw,.119,.009],
      [.28,sw*.94,.114,.006],[.39,sw*.86,.105],[.53,.122,.092,-.004],
      [.62,.12,.088,-.006],[.70,.125,.09,-.005],[.76,.13,.095,0,2],
      [.775,.132,.096,0,3],[.83,.137,.099,0,2],[.94,hw+.073,.109,-.005,2],
      [1.03,hw+.074,.11,-.012,2],[1.10,hw+.05,.098,-.013,2],
      [1.16,.084,.072,-.004,2],[1.2,0,0,0,2]
    ],1,pelvis,36);
    // The nose landmark is the front of the head, not the skull centre.
    if(j[0]){
      const ears=j[3]&&j[4]?mix(j[3],j[4]):null;
      const face=ears?unit(sub(j[0],ears),front):front;
      const side=perpendicular(face,ears?sub(j[4],j[3]):across);
      const vertical=unit(cross(face,side),spine);
      const skull=move(move(j[0],face,-.099),vertical,-.025);
      loft(move(top,spine,.046),skull,across,[
        [0,0],[.15,.071,.069],[.4,.053,.057],[.62,.047,.054],[.92,.055],[1,0]
      ]);
      loft(move(skull,vertical,-.114),move(skull,vertical,.12),side,[
        [0,0],[.035,.034,.04,-.009],[.095,.055,.066,-.009],
        [.2,.073,.085,-.008],[.34,.081,.095,-.008],[.48,.079,.096,-.006],
        [.57,.076,.09,.001],[.65,.073,.082,.008],[.73,.067,.07,.017],
        [.84,.055,.051,.032],[.93,.037,.033,.046],[.99,.019,.017,.055],[1,0,0,.055]
      ],0,side,32);
      for(const sign of [-1,1])oval(move(skull,side,sign*.077),vertical,side,.011,.027,.016);
    }
    for(const i of [0,1]){
      const sign=i?1:-1;
      const shoulder=j[5+i],elbow=j[7+i],wrist=j[9+i];
      const thigh=j[11+i],knee=j[13+i],ankle=j[15+i];
      const name=i?'right':'left';
      if(elbow){
        const axis=unit(sub(elbow,shoulder));
        const width=unit(cross(axis,front),across);
        loft(shoulder,elbow,width,[
          [-.19,0],[-.16,.039],[-.08,.064,.068],[.02,.074,.075],[.13,.073,.074],
          [.23,.063,.067],[.29,.06,.065],[.32,.059,.063,0,3],
          [.36,.056,.062],[.47,.054,.062,.004],[.59,.052,.057,.005],
          [.73,.044,.049],[.87,.039,.04],[.98,.038],[1.08,.031],[1.15,0]
        ].map(r=>r[0]<=.29?[r[0],r[1],r[2]??r[1],0,1]:r));
      }else oval(shoulder,spine,across,.069,.073,.073,1);
      if(elbow&&wrist){
        const axis=unit(sub(wrist,elbow));
        const width=perpendicular(axis,across);
        loft(elbow,wrist,width,[
          [-.14,0],[-.08,.033],[.01,.042],[.13,.048,.049],[.23,.048,.05],
          [.37,.044,.046],[.55,.036,.038],[.72,.029,.031],[.84,.027,.027],
          [.87,.029,.029,0,3],[.94,.028,.028,0,3],[.96,.026,.026],[1,.026],[1.09,0]
        ]);
        const finger=hint(name+'Index');
        const dir=finger?unit(mix(axis,unit(sub(finger,wrist),axis),.64),axis):axis;
        const palm=perpendicular(dir,front);
        const normal=cross(palm,dir);
        const base=move(wrist,dir,.079);
        loft(wrist,base,palm,[[-.2,0],[0,.026,.022],[.31,.034,.023],[.72,.037,.021],[1,.034,.016],[1.17,0]]);
        for(let k=0;k<4;k++){
          const root=move(base,palm,(k-1.5)*.016);
          const tip=move(move(root,dir,[.063,.072,.067,.052][k]),normal,sign*.021);
          loft(root,tip,palm,[[-.2,0],[0,.0085],[.46,.008, .008,-sign*.006],[.88,.0065],[1,0]],0,palm,10);
        }
        const thumb=move(move(wrist,dir,.039),palm,.025);
        loft(thumb,move(move(thumb,dir,.055),palm,.025),normal,[[-.25,0],[0,.015],[.4,.013],[.84,.01],[1,0]]);
      }
      if(knee){
        loft(thigh,knee,pelvis,[
          [-.19,0],[-.13,.055,.07],[0,.082,.101,-.009],[.145,.085,.103,-.008],
          [.28,.083,.095],[.43,.078,.089,.006],[.47,.077,.086,.007,3],
          [.49,.074,.083,.007,0],[.56,.071,.08,.009,0],[.69,.064,.071,.009,0],
          [.8,.056,.06,.004,0],[.92,.049,.053,0,0],[1,.05,.053,0,0],
          [1.09,.039,.04,0,0],[1.14,0,0,0,0]
        ],2);
      }
      if(knee&&ankle){
        loft(knee,ankle,pelvis,[
          [-.13,0],[-.07,.039],[0,.049,.052],[.12,.05,.054,-.006],
          [.26,.054,.064,-.014],[.35,.054,.063,-.016],[.48,.047,.056,-.015],
          [.62,.037,.045,-.013],[.78,.03,.035,-.008],[.91,.028,.032,-.004],
          [.98,.031,.033],[1.05,.024],[1.1,0]
        ]);
      }
      if(ankle){
        const toe=hint(name+'Toe');
        const rest=unit(add(cross(pelvis,down),pelvis,sign*.22));
        const delta=toe?sub(toe,ankle):[0,0,0];
        const aim=[delta[0],0,delta[2]];
        const forward=length(aim)>.06&&dot(aim,rest)>0?
          unit(mix(rest,unit(aim),.55)):rest;
        const width=unit(cross(down,forward),pelvis);
        const sole=move(ankle,down,.038);
        loft(move(sole,forward,-.062),move(sole,forward,.178),width,[
          [0,0],[.045,.029,.033,-.001],[.14,.039,.05,.013],[.26,.043,.058,.022],
          [.39,.043,.05,.014],[.57,.047,.037,.002],[.74,.051,.031,-.004],
          [.88,.048,.025,-.009],[.97,.032,.019,-.012],[1,0,0,-.01]
        ],4);
        feet.push(move(move(sole,down,.034),forward,.035));
      }
    }
    return feet;
  }

  // Per-pixel depth makes a forearm passing behind the torso disappear correctly.
  // Interpolate vertex light, then add contact shading from neighboring depths.
  const buffers=new WeakMap();
  function render(ctx,frame,project,{sport=false,reference=false,hints=true,layer=false,jersey=null}={}){
    const w=ctx.canvas.width,h=ctx.canvas.height,N=w*h;
    let buf=buffers.get(ctx);
    if(!buf||buf.z.length!==N){
      buf={z:new Float32Array(N),light:new Float32Array(N),id:new Uint8Array(N)};
      buffers.set(ctx,buf);
    }
    const {z,light,id}=buf;
    z.fill(1e5);
    const palette=[
      [236,242,247],
      jersey|| (sport?(reference?[35,178,155]:[24,112,115]):[224,234,241]),
      sport?[37,55,74]:[197,213,224],
      reference?[250,156,78]:[24,159,145],
      [249,250,248]
    ];
    function triangle(a,b,c,material){
      const bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1];
      const det=bx*cy-by*cx;
      if(Math.abs(det)<1e-6)return;
      const x0=Math.max(0,Math.ceil(Math.min(a[0],b[0],c[0]))),x1=Math.min(w-1,Math.floor(Math.max(a[0],b[0],c[0])));
      const y0=Math.max(0,Math.ceil(Math.min(a[1],b[1],c[1]))),y1=Math.min(h-1,Math.floor(Math.max(a[1],b[1],c[1])));
      for(let y=y0;y<=y1;y++){
        for(let x=x0;x<=x1;x++){
          const u=((x-a[0])*cy-(y-a[1])*cx)/det;
          const v=((y-a[1])*bx-(x-a[0])*by)/det;
          if(u<-.00001||v<-.00001||u+v>1.00001)continue;
          const depth=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]),index=y*w+x;
          if(depth>=z[index])continue;
          z[index]=depth;
          id[index]=material;
          light[index]=a[3]+u*(b[3]-a[3])+v*(c[3]-a[3]);
        }
      }
    }
    function emit(rings){
      const grid=rings.map(r=>r.ring.map(project)),n=grid[0].length;
      grid.forEach((row,i)=>{
        const before=grid[Math.max(i-1,0)],after=grid[Math.min(i+1,grid.length-1)];
        row.forEach((point,k)=>{
          const side=i===0?after:i===grid.length-1?before:row;
          const tangent=sub(side[(k+1)%n],side[(k+n-1)%n]);
          const normal=unit(cross(sub(after[k],before[k]),tangent));
          const [x,y,d]=normal;
          const diffuse=Math.max(0,-.54*x-.7*y-.47*d);
          const rim=Math.max(0,.88*x-.32*y+.36*d);
          const sheen=Math.pow(Math.max(0,-.315*x-.41*y-.855*d),18);
          point[3]=.57-.09*y+.43*diffuse+.43*rim*rim+.114*sheen;
        });
        if(!i)return;
        for(let k=0;k<n;k++){
          const next=(k+1)%n;
          triangle(before[k],row[k],row[next],rings[i].paint);
          triangle(before[k],row[next],before[next],rings[i].paint);
        }
      });
    }
    const feet=sculpt(frame,emit,hints).map(project);
    const bg=ctx.createRadialGradient(w*.35,h*.38,0,w*.45,h*.52,w*.77);
    bg.addColorStop(0,'#f8fafb');bg.addColorStop(.64,'#dfe8ec');bg.addColorStop(1,'#bfced7');
    if(layer)ctx.clearRect(0,0,w,h);
    else {ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);}
    function shade(x,y,sx,sy,opacity){
      ctx.save();ctx.translate(x,y);ctx.scale(sx,sy);
      const g=ctx.createRadialGradient(0,0,0,0,0,1);
      g.addColorStop(0,'rgba(28,50,67,'+opacity+')');g.addColorStop(1,'rgba(28,50,67,0)');
      ctx.fillStyle=g;ctx.fillRect(-1,-1,2,2);ctx.restore();
    }
    if(feet.length&&!layer){
      const floor=Math.max(...feet.map(q=>q[1]));
      shade(w*.54,floor,w*.37,h*.043,.18);
      for(const [x,y] of feet)shade(x,y,w*.097,h*.016,.42);
    }
    const image=ctx.getImageData(0,0,w,h),pixels=image.data;
    const offsets=[-1,1,-w,w,-5,5,-5*w,5*w,-11*w+7,-11*w-7,11*w-7,11*w+7];
    for(let index=0;index<N;index++){
      if(z[index]===1e5)continue;
      let ao=0;
      for(const off of offsets){
        const dz=z[index]-z[index+off];
        if(dz>2&&dz<w*.18)ao+=Math.min(1,dz/12)*(1-dz/(w*.18));
      }
      const color=palette[id[index]],v=Math.max(.25,light[index]-.031*ao);
      const spec=Math.max(0,v-.93)*85;
      pixels[4*index+3]=255;
      pixels[4*index]=color[0]*v+spec-11*(1-v);
      pixels[4*index+1]=color[1]*v+spec;
      pixels[4*index+2]=color[2]*v+spec+20*(1-v);
    }
    ctx.putImageData(image,0,0);
  }
  return {render,sculpt,soften};
})();
