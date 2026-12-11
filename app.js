const $=id=>document.getElementById(id);
const door=$('door'), supplement=$('supplement'), answer=$('answer'), status=$('status');
const cdn='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
let indexLoad, sessionLoad, candidates=[], revision=0, pendingWorker;
const urls=new Map();
const getIndex=()=>indexLoad??=fetch('./data/index.json').then(r=>{
  if(!r.ok)throw Error('无法加载识别资源，请重试。');
  return r.json();
}).catch(e=>{indexLoad=null;throw e;});
async function session(){
  return sessionLoad??=(async()=>{
    if(!globalThis.ort)throw Error('识别组件加载失败，请刷新网页。');
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths=cdn;
    const {model}=await getIndex();
    const parts=await Promise.all(model.map(name=>fetch('./data/'+name).then(r=>{
      if(!r.ok)throw Error('门图模型加载失败，请重试。');
      return r.arrayBuffer();
    })));
    const bytes=new Uint8Array(parts.reduce((sum,v)=>sum+v.byteLength,0));
    let offset=0;
    for(const part of parts){bytes.set(new Uint8Array(part),offset);offset+=part.byteLength;}
    return ort.InferenceSession.create(bytes,{executionProviders:['wasm']});
  })().catch(e=>{sessionLoad=null;throw e;});
}
function context(w,h){
  const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
  return canvas.getContext('2d',{willReadFrequently:true});
}
function inputTensor(image){
  const ctx=context(128,128);
  const ratio=120/Math.max(image.width,image.height), w=Math.max(1,Math.round(image.width*ratio)), h=Math.max(1,Math.round(image.height*ratio));
  ctx.fillStyle='rgb(23,29,35)';ctx.fillRect(0,0,128,128);
  ctx.imageSmoothingQuality='high';
  ctx.drawImage(image,Math.floor((128-w)/2),Math.floor((128-h)/2),w,h);
  const {data}=ctx.getImageData(0,0,128,128), result=new Float32Array(3*128*128);
  for(let i=0;i<128*128;i++)for(let c=0;c<3;c++)result[c*128*128+i]=(data[i*4+c]/255-.24)/.14;
  return new ort.Tensor('float32',result,[1,3,128,128]);
}
function imageQuery(image,scale){
  const w=Math.round(image.width*scale),h=Math.round(image.height*scale);
  if(Math.min(w,h)<15) return null;
  const ctx=context(w,h);
  ctx.imageSmoothingQuality='high';ctx.drawImage(image,0,0,w,h);
  const {data}=ctx.getImageData(0,0,w,h),gray=new Uint8Array(w*h);
  for(let i=0;i<gray.length;i++)gray[i]=Math.round(data[i*4]*.299+data[i*4+1]*.587+data[i*4+2]*.114);
  return {w,h,gray};
}
function preview(input,file){
  const area=input.parentElement, photo=area.querySelector('img'), label=area.querySelector('span');
  if(urls.has(input))URL.revokeObjectURL(urls.get(input));
  if(file){const url=URL.createObjectURL(file);urls.set(input,url);photo.src=url;}
  else {photo.removeAttribute('src');urls.delete(input);}
  photo.hidden=!file;label.hidden=Boolean(file);
}
function render(id,items){
  $(id).replaceChildren(...items.map(({label,score},i)=>{
    const row=document.createElement('li'), name=document.createElement('span'), value=document.createElement('span');
    name.textContent=(i+1)+'. '+label;value.textContent=score.toFixed(3);value.className='score';
    row.append(name,value);return row;
  }));
}
function reset(){
  revision++;pendingWorker?.terminate();pendingWorker=null;candidates=[];
  for(const input of [door,supplement]){input.value='';preview(input);}
  supplement.disabled=true;$('paste-supplement').disabled=true;supplement.parentElement.querySelector('span').textContent='先输入侧门图';
  render('door-ranks',[]);render('supp-ranks',[]);
  answer.textContent='等待门图';status.textContent='图片在浏览器内处理。首次识别需加载模型。';
}
async function decode(file){
  if(!file?.type.startsWith('image/')||file.size>20*1024*1024)throw Error('请选择 20 MB 以内的图片。');
  let image;
  try{image=await createImageBitmap(file);}catch{throw Error('无法打开这张图片，请试试 PNG 或 JPG。');}
  if(Math.min(image.width,image.height)<25||Math.max(image.width,image.height)>5000){
    image.close();throw Error('请裁好局部小地图，图像宽高需在 25–5000 像素内。');
  }
  return image;
}
async function runDoor(file){
  reset();
  const token=revision;
  answer.textContent='识别门图中';status.textContent='首次识别会加载模型，可能需要片刻。';
  let image;
  try{
    image=await decode(file);
    if(token!==revision)return;
    preview(door,file);
    const model=await session();
    if(token!==revision)return;
    const {logits}=await model.run({image:inputTensor(image)});
    if(token!==revision)return;
    const values=Array.from(logits.data), max=Math.max(...values), exp=values.map(v=>Math.exp(v-max)), sum=exp.reduce((a,b)=>a+b);
    candidates=exp.map((v,i)=>({score:v/sum,label:'map_'+String(i+1).padStart(2,'0')})).sort((a,b)=>b.score-a.score).slice(0,5);
    render('door-ranks',candidates);
    supplement.disabled=false;$('paste-supplement').disabled=false;supplement.parentElement.querySelector('span').textContent='选择或拖入补充图';
    const good=candidates[0].score>=.8&&candidates[0].score-candidates[1].score>=.2;
    answer.textContent=good?candidates[0].label:'等待补充图';
    status.textContent=good?'门图已确认。可以用补充图复核。':'已筛出 5 张候选地图，请输入补充图。';
  }catch(e){if(token===revision){answer.textContent='识别未完成';status.textContent=e.message;}}
  finally{image?.close();}
}
async function runSupplement(file){
  if(!candidates.length)return;
  const token=++revision;
  pendingWorker?.terminate();
  render('supp-ranks',[]);preview(supplement);
  answer.textContent='比较候选地图';status.textContent='只在门图筛出的 5 张地图中比较。';
  let image;
  try{
    image=await decode(file);const {atlas}=await getIndex();
    if(token!==revision)return;
    preview(supplement,file);
    const images=[.65,.78,.91,1,1.10,1.28,1.50].map(r=>imageQuery(image,.5*r)).filter(Boolean);
    const worker=new Worker('matcher.js');pendingWorker=worker;
    worker.onmessage=({data})=>{
      worker.terminate();if(token!==revision)return;pendingWorker=null;
      if(data.error){answer.textContent='尚未确认';status.textContent=data.error;return;}
      render('supp-ranks',data.result);
      const [top,next]=data.result, good=top.score>=.50&&top.score-next.score>=.035;
      answer.textContent=good?top.label:'尚未确认';
      status.textContent=good?'已使用补充图确认。':'匹配分偏低或前两名接近，请换一张补充图。';
    };
    worker.onerror=()=>{worker.terminate();if(token===revision){pendingWorker=null;answer.textContent='尚未确认';status.textContent='补充识别加载失败，请重试。';}};
    worker.postMessage({images,atlas,labels:candidates.map(v=>v.label)},images.map(im=>im.gray.buffer));
  }catch(e){if(token===revision){answer.textContent='尚未确认';status.textContent=e.message;}}
  finally{image?.close();}
}
for(const [input,run] of [[door,runDoor],[supplement,runSupplement]]){
  input.addEventListener('change',()=>{const file=input.files[0];if(file)run(file);});
  const area=input.parentElement;
  area.addEventListener('dragover',e=>{e.preventDefault();if(!input.disabled)area.classList.add('drag');});
  area.addEventListener('dragleave',()=>area.classList.remove('drag'));
  area.addEventListener('drop',e=>{e.preventDefault();area.classList.remove('drag');if(!input.disabled&&e.dataTransfer.files[0])run(e.dataTransfer.files[0]);});
}
$('reset').addEventListener('click',reset);

function clipboardFile(blob,type){
  return new File([blob],'clipboard.'+(type.split('/')[1]||'png'),{type});
}
document.addEventListener('paste',event=>{
  const payload=event.clipboardData;
  if(!payload)return;
  const file=Array.from(payload.files).find(item=>item.type.startsWith('image/'))??
    Array.from(payload.items).find(item=>item.kind==='file'&&item.type.startsWith('image/'))?.getAsFile();
  if(!file){
    status.textContent='请先截图或复制一张图片，再回到网页按 Ctrl+V。';
    return;
  }
  event.preventDefault();
  if(!candidates.length||door.parentElement.contains(event.target)||event.target===$('paste-door')){
    runDoor(file);
  }else{
    runSupplement(file);
  }
});
async function pasteImage(run){
  if(!navigator.clipboard?.read){
    status.textContent='请先截图或复制图片，然后在网页里按 Ctrl+V。';
    return;
  }
  try{
    const items=await navigator.clipboard.read();
    for(const item of items){
      const type=item.types.find(t=>t.startsWith('image/'));
      if(type){run(clipboardFile(await item.getType(type),type));return;}
    }
    status.textContent='剪贴板里没有图片，请先截图或复制图片。';
  }catch{
    status.textContent='浏览器未允许读取剪贴板。请使用 Ctrl+V，或直接选择图片文件。';
  }
}
$('paste-door').addEventListener('click',()=>pasteImage(runDoor));
$('paste-supplement').addEventListener('click',()=>pasteImage(runSupplement));
