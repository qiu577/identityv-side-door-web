const $=id=>document.getElementById(id);
const door=$('door'), supplement=$('supplement'), answer=$('answer'), status=$('status');
const cdn='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
let indexLoad, sessionLoad, candidates=[], revision=0, pendingWorker, atlasLabel, doorConfirmed=false, doorDecision=null;
const urls=new Map();
const getIndex=()=>indexLoad??=fetch('./data/index-v2.json').then(r=>{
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
  const {data}=ctx.getImageData(0,0,w,h),gray=new Uint8Array(w*h),color=new Uint8Array(w*h);
  for(let i=0;i<gray.length;i++){
    const r=data[i*4],g=data[i*4+1],b=data[i*4+2];
    gray[i]=Math.round(r*.299+g*.587+b*.114);
    color[i]=(b>=62&&b-r>=5&&b-g>=3)?1:((r>=64&&r-b>=10&&r-g>=4)?2:0);
  }
  return {w,h,gray,color};
}
function preview(input,file){
  const area=input.parentElement, photo=area.querySelector('img'), label=area.querySelector('span');
  if(urls.has(input))URL.revokeObjectURL(urls.get(input));
  if(file){const url=URL.createObjectURL(file);urls.set(input,url);photo.src=url;}
  else {photo.removeAttribute('src');urls.delete(input);}
  photo.hidden=!file;label.hidden=Boolean(file);
}
const originalMaps={"map_01":"map_01_1st.png","map_02":"map_02_1st.png","map_03":"map_03_1st.png","map_04":"map_04_1st.png","map_05":"map_05_1st.png","map_06":"map_06_1st.png","map_07":"map_07_1st.png","map_08":"map_08_1st.png","map_09":"map_09_1st.png","map_10":"map_10_1st.png","map_11":"map_11_1st.png","map_12":"map_12_1st.png","map_13":"map_13_1st.png","map_14":"map_14_1st.png","map_15":"map_15_1st.png","map_16":"map_16_1st.png","map_17":"map_17_1st.png","map_18":"map_18_1st.png","map_19":"map_19_1st.png","map_20":"map_20_1st.png","map_21":"map_21_1st.png","map_22":"map_22_1st.png","map_23":"map_23_1st(03).jpg","map_24":"map_24_1st(11).png","map_25":"map_25_1st(10).jpg","map_26":"map_26_1st(07).jpg","map_27":"map_27_1st(02).jpg","map_28":"map_28_1st(04).jpg"};
async function showAtlas(label,confirmed=false){
  const picture=$('atlas-map'), state=$('atlas-state'), link=$('atlas-open');
  const changed=atlasLabel!==label;
  atlasLabel=label;
  state.dataset.kind=confirmed?'confirmed':'pending';
  state.textContent=label?(confirmed?'已确认 · ':'最可能 · 待确认 · ')+label:'输入门图后显示';
  if(changed||!label){picture.hidden=true;link.hidden=true;}
  if(!label){picture.removeAttribute('src');link.removeAttribute('href');return;}
  if(!changed&&!picture.hidden)return;
  const path='./data/original/'+encodeURIComponent(originalMaps[label]);
  const candidate=new Image();
  candidate.src=path;
  try{
    await candidate.decode();
    if(atlasLabel!==label)return;
    picture.src=path;
    link.href=path;
    picture.hidden=false;
    link.hidden=false;
  }catch{if(atlasLabel===label){picture.hidden=true;link.hidden=true;state.textContent+=' · 原图加载失败';}}
}
function render(id,items){
  $(id).replaceChildren(...items.map(({label,score,structure},i)=>{
    const row=document.createElement('li'), name=document.createElement('span'), value=document.createElement('span');
    name.textContent=(i+1)+'. '+label;value.textContent=Number.isFinite(structure)?'结构 '+structure.toFixed(3)+' / CNN '+score.toFixed(3):score.toFixed(3);value.className='score';
    row.append(name,value);return row;
  }));
}
function reset(){
  revision++;pendingWorker?.cancel();pendingWorker=null;candidates=[];
  doorConfirmed=false;doorDecision=null;
  $('confirm-door').disabled=true;$('confirm-door').textContent='确认';
  $('reset-door').disabled=true;$('reset-supplement').disabled=true;
  showAtlas(null);$('guide').hidden=false;
  $('paste-door').textContent='粘贴门图';$('paste-supplement').textContent='粘贴补充图';
  for(const input of [door,supplement]){input.value='';preview(input);}
  supplement.disabled=true;$('paste-supplement').disabled=true;supplement.parentElement.querySelector('span').textContent='先确认门图';
  render('door-ranks',[]);render('supp-ranks',[]);
  answer.textContent='等待门图';status.textContent='图片在浏览器内处理。首次识别需加载模型。';
}
function acceptDoor(){
  if(!candidates.length||doorConfirmed)return;
  doorConfirmed=true;
  $('confirm-door').disabled=true;$('confirm-door').textContent='已确认门图';
  supplement.disabled=false;$('paste-supplement').disabled=false;
  supplement.parentElement.querySelector('span').textContent='选择或拖入补充图';
  $('paste-supplement').focus();
  status.textContent='门图已确认输入。复制补充截图后，回到网页按 Ctrl+C 或 Ctrl+V。';
}
function resetSupplement(){
  if(!doorConfirmed)return;
  revision++;pendingWorker?.cancel();pendingWorker=null;
  supplement.value='';preview(supplement);render('supp-ranks',[]);
  $('reset-supplement').disabled=true;
  $('paste-supplement').textContent='粘贴补充图';
  showAtlas(doorDecision||candidates[0].label,Boolean(doorDecision));
  answer.textContent=doorDecision||'等待补充图';
  status.textContent='补充图已清除。可重新选择或粘贴补充图。';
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
  $('reset-door').disabled=false;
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
    const ranked=exp.map((v,i)=>({score:v/sum,label:'map_'+String(i+1).padStart(2,'0')})).sort((a,b)=>b.score-a.score).slice(0,5);
    const {result:scores}=await runMatch(image,ranked.map(v=>v.label),'door');
    if(token!==revision)return;
    const found=new Map(scores.map(item=>[item.label,item.score]));
    const threshold=Math.max(.42,(scores[0]?.score??-1)-.24);
    candidates=(scores[0]?.score??-1)>=.55?
      ranked.map(item=>({...item,structure:found.get(item.label)})).filter(item=>item.structure>=threshold)
            .sort((a,b)=>b.structure-a.structure||b.score-a.score):
      ranked.map(item=>({...item,structure:found.get(item.label)}));
    render('door-ranks',candidates);
    $('guide').hidden=true;$('paste-door').textContent='重新粘贴门图';
    $('confirm-door').disabled=false;
    const [best,second]=candidates;
    const good=best.score>=.80&&best.structure>=.55&&(!second||
      (best.structure-second.structure>=.10&&best.score-Math.max(...candidates.slice(1).map(c=>c.score))>=.20));
    doorDecision=good?best.label:null;
    showAtlas(best.label,good);
    answer.textContent=good?best.label:'待补充确认';
    status.textContent='已保留 '+candidates.length+' 张候选。点击门图下的「确认」进入补充图步骤。';
  }catch(e){if(token===revision){answer.textContent='识别未完成';status.textContent=e.message;}}
  finally{image?.close();}
}
async function runMatch(image,labels,mode){
  const {atlas,doorFeature}=await getIndex();
  const global=new Set([.65,.78,.91,1,1.10,1.28,1.50]);
  const scales=mode==='door'?[.50,.60,.69,.78,.91,1,1.10,1.28,1.50,1.75]:
    [.50,.60,.65,.69,.78,.91,1,1.10,1.28,1.50,1.75];
  const longest=Math.max(image.width,image.height);
  const bases=mode==='supplement'&&longest>420?[310/longest,380/longest]:[1];
  const images=bases.flatMap(base=>scales.map(r=>{
    const im=imageQuery(image,.5*r*base);
    return im?{...im,global:global.has(r)}:null;
  })).filter(Boolean);
  const doorImage=imageQuery(image,Math.min(1,420/Math.max(image.width,image.height)));
  if(!doorImage)throw Error('图像太小，请换一张。');
  return new Promise((resolve,reject)=>{
    const worker=new Worker('matcher-v3.js');
    const job={cancel:()=>finish(null,Error('已取消'))};
    const finish=(result,error)=>{
      worker.terminate();if(pendingWorker===job)pendingWorker=null;
      if(error)reject(error);else resolve(result);
    };
    pendingWorker=job;
    worker.onmessage=({data})=>finish(data,data.error?Error(data.error):null);
    worker.onerror=()=>finish(null,Error('轮廓匹配加载失败，请重试。'));
    worker.postMessage({images,atlas,labels,doorFeature,doorImage,mode},
      [...images.flatMap(im=>[im.gray.buffer,im.color.buffer]),doorImage.gray.buffer,doorImage.color.buffer]);
  });
}
async function runSupplement(file){
  if(!doorConfirmed)return;
  const token=++revision;
  $('reset-supplement').disabled=false;
  pendingWorker?.cancel();
  render('supp-ranks',[]);preview(supplement);
  showAtlas(atlasLabel,false);
  answer.textContent='比较候选地图';status.textContent='只在门图保留的候选中比较。';
  let image;
  try{
    image=await decode(file);
    if(token!==revision)return;
    preview(supplement,file);$('paste-supplement').textContent='重新粘贴补充图';
    const {result,expanded}=await runMatch(image,candidates.map(v=>v.label),'supplement');
    if(token!==revision)return;
    render('supp-ranks',result);
    const [top,next]=result;
    const good=expanded?top.score>=.60&&(!next||top.score-next.score>=.10):
      top.score>=.50&&(!next||top.score-next.score>=.035);
    if(good)showAtlas(top.label,true);
    answer.textContent=good?top.label:'尚未确认';
    status.textContent=good?(expanded?'原候选未匹配，已扩大到 28 张底图并确认。':'已使用补充图确认。'):
      (expanded?'已尝试全部 28 张底图，仍未确认。请换一张补充图。':'匹配分偏低或前两名接近，请换一张补充图。');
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
$('reset-door').addEventListener('click',reset);
$('confirm-door').addEventListener('click',acceptDoor);
$('reset-supplement').addEventListener('click',resetSupplement);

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
  if(!doorConfirmed){
    runDoor(file);
  }else{
    runSupplement(file);
  }
});
async function pasteImage(run){
  const token=revision;
  if(!navigator.clipboard?.read){
    status.textContent='请先截图或复制图片，然后在网页里按 Ctrl+V。';
    return;
  }
  try{
    const items=await navigator.clipboard.read();
    if(token!==revision)return;
    for(const item of items){
      const type=item.types.find(t=>t.startsWith('image/'));
      if(type){const blob=await item.getType(type);if(token===revision)run(clipboardFile(blob,type));return;}
    }
    status.textContent='剪贴板里没有图片，请先截图或复制图片。';
  }catch{
    if(token!==revision)return;
    status.textContent='浏览器未允许读取剪贴板。请使用 Ctrl+V，或直接选择图片文件。';
  }
}
$('paste-door').addEventListener('click',()=>pasteImage(runDoor));
$('paste-supplement').addEventListener('click',()=>pasteImage(runSupplement));

document.addEventListener('keydown',event=>{
  if(!doorConfirmed||!event.ctrlKey||event.altKey||event.shiftKey||event.repeat||
     event.key.toLowerCase()!=='c'||String(window.getSelection()).length||
     event.target.matches?.('input:not([type=file]),textarea,[contenteditable]'))return;
  event.preventDefault();
  pasteImage(runSupplement);
});
