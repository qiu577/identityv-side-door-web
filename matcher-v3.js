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

const tiles=new Map();
function getTile(name, type){
  if(!tiles.has(name)){
    tiles.set(name,fetch('./data/'+name+'.bin').then(response=>{
      if(!response.ok) throw Error('地图特征加载失败，请重试。');
      return response.arrayBuffer();
    }).then(data=>new type(data)).catch(error=>{tiles.delete(name);throw error;}));
  }
  return tiles.get(name);
}

function findDoor({gray,w,h}, encoded){
  const bytes=Int8Array.from(atob(encoded),c=>c.charCodeAt(0));
  let best={score:.67};
  for(let n=9;n<=Math.min(45,w-2,h-2);n+=2){
    for(const flip of [false,true]){
      const samples=[];
      let sum=0,energy=0;
      const stride=Math.max(1,Math.round(n/9));
      for(let y=1;y<n-1;y+=stride) for(let x=1;x<n-1;x+=stride){
        const xx=Math.min(48,Math.round((x+.5)*49/n-.5));
        const yy=Math.min(48,Math.round((y+.5)*49/n-.5));
        const t=bytes[yy*49+(flip?48-xx:xx)];
        samples.push([y*w+x,t]);sum+=t;energy+=t*t;
      }
      const count=samples.length, refVariance=energy-sum*sum/count;
      for(let y=0;y+n<=h;y+=2)for(let x=0;x+n<=w;x+=2){
        const origin=y*w+x;
        let ab=0,a=0,aa=0;
        for(const [i,t] of samples){const v=gray[origin+i];a+=v;aa+=v*v;ab+=v*t;}
        const diff=aa-a*a/count;
        if(diff<count*60)continue;
        const score=(ab-a*sum/count)/Math.sqrt(diff*refVariance);
        if(score>best.score)best={x:x+n/2,y:y+n/2,score};
      }
    }
  }
  return best.x===undefined?null:best;
}

function anchorFeatures(im){
  const {gray,w,h,color}=im, smooth=new Float32Array(gray.length);
  const mirror=(n,size)=>n<0?1:n>=size?size-2:n;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const a=mirror(y-1,h)*w,b=y*w,c=mirror(y+1,h)*w,l=mirror(x-1,w),r=mirror(x+1,w);
    smooth[b+x]=(gray[a+l]+2*gray[a+x]+gray[a+r]+2*gray[b+l]+4*gray[b+x]+2*gray[b+r]+gray[c+l]+2*gray[c+x]+gray[c+r])/4080;
  }
  const gradients=[];
  for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){
    const i=y*w+x;
    const a=smooth[i-w+1]+2*smooth[i+1]+smooth[i+w+1]-smooth[i-w-1]-2*smooth[i-1]-smooth[i+w-1];
    const b=smooth[i+w-1]+2*smooth[i+w]+smooth[i+w+1]-smooth[i-w-1]-2*smooth[i-w]-smooth[i-w+1];
    const mag=Math.hypot(a,b);if(mag>.035)gradients.push({x,y,a,b,mag});
  }
  const counts=[0,0,0], paints=[];
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){const code=color[y*w+x];if(code){counts[code]++;paints.push({x,y,code});}}
  const limit=gradients.length>(w*h*.03)?gradients.map(p=>p.mag).sort((a,b)=>b-a)[Math.floor(w*h*.03)]*.25:.035;
  const edges=gradients.filter(p=>p.mag>=Math.max(.035,limit));
  const subsample=(list,max)=>list.length<=max?list:list.filter((_,i)=>Math.floor((i+1)*max/list.length)>Math.floor(i*max/list.length));
  return {edges:subsample(edges,1000),paints:subsample(paints,1600).filter(p=>counts[p.code]>=14)};
}

function anchoredMatch(edgeTile,colors,w,h,ax,ay,im,obsX,obsY){
  const {edges,paints}=im;
  if(edges.length<14)return -1;
  let best=-1;
  const energy=edges.reduce((total,p)=>total+p.a*p.a+p.b*p.b,0);
  const pc=paints.reduce((a,p)=>(a[p.code]++,a),[0,0,0]), amount=(pc[1]?.35:0)+(pc[2]?.65:0);
  const colorWeight=pc[2]?.50:pc[1]?.20:0;
  for(let dy=-7;dy<=7;dy++)for(let dx=-7;dx<=7;dx++){
    const bx=ax-obsX+dx,by=ay-obsY+dy;
    let dot=0,test=0;
    for(const p of edges){
      const x=p.x+bx,y=p.y+by;
      if(x<0||x>=w||y<0||y>=h)continue;
      const j=2*(y*w+x),a=edgeTile[j],b=edgeTile[j+1];dot+=a*p.a+b*p.b;test+=a*a+b*b;
    }
    if(test<=0)continue;
    let score=dot/Math.sqrt(energy*test);
    if(colorWeight){
      const hit=[0,0,0];
      for(const p of paints){
        const x=p.x+bx,y=p.y+by;
        if(x>=0&&x<w&&y>=0&&y<h&&colors[y*w+x]===p.code)hit[p.code]++;
      }
      const color=(pc[1]?.35*(2*hit[1]/pc[1]-1):0)+(pc[2]?.65*(2*hit[2]/pc[2]-1):0);
      score=(1-colorWeight)*score+colorWeight*color/amount;
    }
    best=Math.max(best,score);
  }
  return best;
}

self.onmessage=async({data})=>{
  try{
    const door=findDoor(data.doorImage,data.doorFeature);
    const anchored=door?data.images.map(im=>({im,features:anchorFeatures(im)})).filter(x=>x.features.edges.length>=14):[];
    const global=data.mode==='supplement'?data.images.filter(im=>im.global).map(im=>sample(im.gray,im.w,im.h)).filter(Boolean):[];
    if(!anchored.length&&!global.length){
      if(data.mode==='door'){self.postMessage({result:[]});return;}
      throw Error('这张图的地图轮廓太少，请换一张补充图。');
    }
    const sortRows=rows=>rows.sort((a,b)=>b.score-a.score||a.label.localeCompare(b.label));
    async function scoreAnchored(label){
      const [w,h,ax,ay]=data.atlas[label];
      const [tile,colors]=await Promise.all([getTile(label+'-edge-v2',Int8Array),getTile(label+'-color',Uint8Array)]);
      if(tile.length!==2*w*h||colors.length!==w*h)throw Error('地图轮廓加载不完整。');
      const score=Math.max(...anchored.map(({im,features})=>anchoredMatch(tile,colors,w,h,ax,ay,features,
          Math.round(door.x*im.w/data.doorImage.w),Math.round(door.y*im.h/data.doorImage.h))));
      return {label,score};
    }
    const rows=anchored.length?sortRows(await Promise.all(data.labels.map(scoreAnchored))):[];
    if(data.mode==='door'){self.postMessage({result:rows});return;}
    const credible=rows[0]?.score>=.50;
    if(credible){self.postMessage({result:rows});return;}
    async function globalScore(label){
      const tile=await getTile(label+'-edge-v2',Int8Array),[w,h]=data.atlas[label];
      return {label,score:Math.max(-1,...global.map(q=>match(tile,w,h,q)))};
    }
    const fallback=sortRows(await Promise.all(data.labels.map(globalScore)));
    const strong=fallback[0].score>=.75&&(fallback.length===1||fallback[0].score-fallback[1].score>=.10);
    if(!anchored.length||strong){self.postMessage({result:fallback});return;}
    const seen=new Set(data.labels);
    const extra=await Promise.all(Object.keys(data.atlas).filter(label=>!seen.has(label)).map(scoreAnchored));
    self.postMessage({result:sortRows(rows.concat(extra)),expanded:true});
  }catch(error){self.postMessage({error:error.message});}
};

