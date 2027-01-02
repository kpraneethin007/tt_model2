/* Per-end pose metrics. Coordinates and angles are 2D image-plane estimates. */
function renderPoseMetrics(data,mode){
 const root=document.querySelector("#poseMetrics");root.replaceChildren();
 if(!data)return;
 for(const side of ["near","far"]){
  const p=data[side];if(!p||!p.samples)continue;
  const title=document.createElement("h4");title.textContent=(mode==="solo_uncalibrated"?"Solo subject":side+" end")+" · "+p.samples+" samples";root.append(title);
  for(const [name,value] of Object.entries(p.mean_angles)){const line=document.createElement("p");line.textContent=name.replaceAll("_"," ")+": "+value+"° average (2D)";root.append(line);}
  for(const [name,series] of Object.entries(p.angles||{})){if(!series.length)continue;const label=document.createElement("p");label.textContent=name.replaceAll("_"," ")+" over time (2D degrees)";root.append(label);const plot=document.createElement("canvas");plot.width=600;plot.height=180;plot.style.width="100%";root.append(plot);chartLine(plot,series,q=>q.t,q=>q.degrees);}
  const canvas=document.createElement("canvas");canvas.width=600;canvas.height=240;canvas.style.width="100%";root.append(canvas);
  const ctx=canvas.getContext("2d");ctx.fillStyle="#8ab3ff";
  const pts=p.positions;if(!pts.length)continue;
  const xs=pts.map(q=>q.x),ys=pts.map(q=>q.y),minx=Math.min(...xs),miny=Math.min(...ys),dx=Math.max(...xs)-minx||1,dy=Math.max(...ys)-miny||1;
  for(const q of pts){ctx.globalAlpha=.35;ctx.beginPath();ctx.arc(15+(q.x-minx)/dx*570,15+(q.y-miny)/dy*210,5,0,Math.PI*2);ctx.fill();}
  const caption=document.createElement("p");caption.textContent="Hip midpoint distribution (independently scaled image coordinates; not metres).";root.append(caption);
 }
}
