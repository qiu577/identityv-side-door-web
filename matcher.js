function sample(gray,w,h,limit=180) {
  const sm=new Float32Array(w*h);
  for(let y=1;y<h-1;y++) for(let x=1;x<w-1;x++) {
    const i=y*w+x;
    sm[i]=(gray[i-w-1]+2*gray[i-w]+gray[i-w+1]+2*gray[i-1]+4*gray[i]+2*gray[i+1]+gray[i+w-1]+2*gray[i+w]+gray[i+w+1])/4080;
  }
  const grid=new Map();
  for(let y=3;y<h-3;y++) for(let x=3;x<w-3;x++) {
    const i=y*w+x;
    const a=sm[i-w+1]+2*sm[i+1]+sm[i+w+1]-sm[i-w-1]-2*sm[i-1]-sm[i+w-1];
    const b=sm[i+w-1]+2*sm[i+w]+sm[i+w+1]-sm[i-w-1]-2*sm[i-w]-sm[i-w+1];
    const energy=a*a+b*b;
    if(energy<.025) continue;
    const key=(y>>2)*w+(x>>2), old=grid.get(key);
    if(!old||old.energy<energy) grid.set(key,{x:x-3,y:y-3,a,b,energy});
  }
  const all=Array.from(grid.values());
  if(all.length<10) return null;
  const picks=all.length>limit ? all.filter((_,i)=>Math.floor((i+1)*limit/all.length)>Math.floor(i*limit/all.length)) : all;
  return {w:w-6,h:h-6,picks};
}

function match(template,w,h,query) {
  if(!query||query.w>w||query.h>h) return -1;
  const step=3, seeds=[], maxX=w-query.w, maxY=h-query.h;
  const positions=Int32Array.from(query.picks,p=>2*(p.y*w+p.x));
  const qa=Float32Array.from(query.picks,p=>p.a), qb=Float32Array.from(query.picks,p=>p.b);
  const energy=query.picks.reduce((sum,p)=>sum+p.energy,0);
  const score=(x,y)=>{
    const offset=2*(y*w+x);
    let dot=0, testEnergy=0;
    for(let k=0;k<positions.length;k++){
      const i=offset+positions[k], a=template[i], b=template[i+1];
      dot+=a*qa[k]+b*qb[k];
      testEnergy+=a*a+b*b;
    }
    return testEnergy>100 ? dot/Math.sqrt(energy*testEnergy) : -1;
  };
  for(let y=0;y<=maxY;y+=step) for(let x=0;x<=maxX;x+=step){
    const s=score(x,y);
    if(seeds.length<8||s>seeds[seeds.length-1].s){
      seeds.push({x,y,s});seeds.sort((a,b)=>b.s-a.s);if(seeds.length>8)seeds.pop();
    }
  }
  let best=-1;
  for(const p of seeds) for(let y=Math.max(0,p.y-3);y<=Math.min(maxY,p.y+3);y++)
    for(let x=Math.max(0,p.x-3);x<=Math.min(maxX,p.x+3);x++) best=Math.max(best,score(x,y));
  return best;
}

const templates=new Map();
async function template(label){
  if(!templates.has(label)) {
    templates.set(label,fetch('./data/'+label+'.bin').then(r=>{
      if(!r.ok)throw Error('地图轮廓加载失败，请重试。');
      return r.arrayBuffer();
    }).then(a=>new Int8Array(a)).catch(e=>{templates.delete(label);throw e;}));
  }
  return templates.get(label);
}
self.onmessage=async({data})=>{
  try{
    const queries=data.images.map(im=>sample(im.gray,im.w,im.h)).filter(Boolean);
    if(!queries.length) throw Error('这张图的地图轮廓太少，请换一张补充图。');
    const result=await Promise.all(data.labels.map(async label=>{
      const tile=await template(label), [w,h]=data.atlas[label];
      if(tile.length!==2*w*h) throw Error('地图轮廓文件不完整。');
      return {label,score:Math.max(...queries.map(q=>match(tile,w,h,q)))};
    }));
    result.sort((a,b)=>b.score-a.score||a.label.localeCompare(b.label));
    self.postMessage({result});
  }catch(error){self.postMessage({error:error.message});}
};
