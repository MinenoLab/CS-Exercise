import { setupVideoEditor } from './video-editor.js';
const $=id=>document.getElementById(id);
let activeTool='positive';
let csrf='',user=null,project=null,media=null,sets=[],setId=null,revision=null,classes=null,owners=null,objects={},dirty=false,timer=null,saving=null,index=0,img=null,scale=1,ox=0,oy=0,history=[],future=[],loading=false,canEdit=false,points=[],candidate=null,selectedJob=null,jobDetails=null,frameMappings=[],mappingKey=null;
let samEpoch=0,samTimer=null,samPreview=null,samSeed=null,samTracking=null,samPollBusy=false,samApplying=false,samRecoveryPending=false;const SAM_MODEL='sam3';
function message(t){$('message').textContent=t;}
async function api(path,data){const options={credentials:'same-origin',headers:{}};if(data!==undefined){options.method='POST';options.headers['X-CSRF-Token']=csrf;if(data instanceof FormData)options.body=data;else{options.headers['Content-Type']='application/json';options.body=JSON.stringify(data);}}const r=await fetch('/api'+path,options);if(!r.ok){let e=await r.json().catch(()=>({detail:r.statusText}));if(r.status===401){show('login');user=null;}throw Error(typeof e.detail==='string'?e.detail:JSON.stringify(e.detail));}return r.json();}
function show(id){$('workspaceActions').hidden=true;for(const n of ['login','projects','workspace','users'])$(n).hidden=n!==id;$('usersBtn').hidden=!user?.system_admin;$('backupOpen').hidden=!user?.system_admin;$('exportOpen').hidden=!user;for(const n of ['logout','passwordBtn'])$(n).hidden=!user;}
function run(fn){return async(...a)=>{try{await fn(...a);}catch(e){message(e.message);}};}
function button(text,fn){const b=document.createElement('button');b.textContent=text;b.onclick=run(fn);return b;}
async function start(){const s=await api('/session');csrf=s.csrf;user=s.user;$('who').textContent=user?.display_name||'';if(user)await projects();else show('login');}
$('loginForm').onsubmit=run(async e=>{e.preventDefault();await api('/login',{username:$('username').value,password:$('password').value});$('password').value='';await start();message('ログインしました．');});
$('logout').onclick=run(async()=>{if(!await flush())return;await api('/logout',{});await start();});

async function projects(){if(!await flush())return;show('projects');const rows=await api('/projects');$('projectRows').replaceChildren();for(const p of rows){const tr=document.createElement('tr');for(const text of [p.name,p.description]){const td=document.createElement('td');td.textContent=text;tr.append(td);}const td=document.createElement('td');td.append(button('開く',()=>openProject(p)));tr.append(td);$('projectRows').append(tr);} $('projectForm').hidden=!(user.system_admin||user.can_create_projects);}
$('projectHome').onclick=run(async event=>{
 if(event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;
 event.preventDefault();
 await projects();
});
$('projectForm').onsubmit=run(async e=>{e.preventDefault();await api('/projects',{name:$('projectName').value,description:$('projectDescription').value});await projects();});
async function openProject(p){if(!await flush())return;project=p;media=null;classes=null;img=null;selectedJob=null;jobDetails=null;points=[];candidate=null;mappingKey=null;show('workspace');fit();const rights=await api(`/projects/${p.id}/capabilities`);canEdit=rights.edit;uiRights=rights;for(const id of ['makeTargets','approveMedia','acceptReedit','clearAbandoned'])$(id).hidden=!rights.manage;$('exportOpen').hidden=!rights.export;$('settingsBtn').hidden=!rights.manage;$('addMedia').hidden=!rights.edit;for(const id of ['classSet','classValue','size','undo','redo'])$(id).disabled=!rights.edit;sets=await api(`/projects/${p.id}/classes`);updateSets();await mediaList();draw();$('workspaceActions').hidden=false;}
function updateSets(){const select=$('classSet');select.replaceChildren();for(const s of sets){const o=new Option('定義版 '+s.id.slice(0,8),s.id);select.add(o);}if(!sets.length){setId=null;}else{if(!sets.some(s=>s.id===setId))setId=sets.at(-1).id;select.value=setId;}updateClasses();}
function updateClasses(){
 const select=$('classValue'),previous=select.value,definitions=sets.find(s=>s.id===setId)?.classes||[];select.replaceChildren();
 if(!definitions.length)select.add(new Option('ラベルを追加してください',''));
 for(const c of definitions)select.add(new Option(`${c.value} ${c.name}`,c.value));
 if(definitions.length&&previous&&[...select.options].some(o=>o.value===previous))select.value=previous;
}
$('classSet').onchange=run(async()=>{if(dirty&&!await flush())return;setId=$('classSet').value;updateClasses();if(classes)changed();});
async function mediaList(){
 const mediaItems=await api(`/projects/${project.id}/media`);
 const list=$('mediaList');
 list.replaceChildren();
 for(const item of mediaItems){
  const row=document.createElement('div');
  row.className='media-row';
  row.dataset.name=item.name;
  row.dataset.state=item.review_state;
  row.dataset.media=item.media_id;
  const open=button('',()=>load(item,0,true));
  open.className='media-open';
  open.title=item.name;
  open.setAttribute('aria-current',String(item.media_id===media?.media_id));
  const thumb=document.createElement('img');
  thumb.alt='';thumb.loading='lazy';thumb.src=`/api/projects/${project.id}/media/${item.media_id}/thumbnail`;
  const copy=document.createElement('span');
  copy.className='media-copy';
  const name=document.createElement('span');
  name.className='media-name';name.textContent=item.name;
  const status=document.createElement('span');
  status.className='media-status';
  if(item.locked){status.textContent='編集ロック中';status.classList.add('approved');}
  else status.textContent=item.review_state==='approved'?'確認済み':'未確認';
  copy.append(name,status);open.append(thumb,copy);row.append(open);
  if(item.kind==='video')row.append(videoEditButton(item),videoLockButton(item));
  list.append(row);
 }
 filterLibrary();
}

function mediaActionIcon(path){
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
 svg.setAttribute('viewBox','0 0 24 24');
 svg.setAttribute('aria-hidden','true');
 const icon=document.createElementNS(svg.namespaceURI,'path');
 icon.setAttribute('d',path);
 svg.append(icon);
 return svg;
}

function videoEditButton(item){
 const allowed=uiRights.edit&&item.frame_count>=2&&!item.locked;
 const btn=button('',async()=>{
  if(btn.disabled)return;
  const projectId=project.id;
  btn.disabled=true;
  try{
   if(!await flush()||!btn.isConnected||$('workspace').hidden)return;
   const prefix=`/projects/${projectId}/media/${item.media_id}`;
   const mapping=await api(prefix+'/mapping');
   const review=await api(prefix+'/review');
   if(project?.id!==projectId||!btn.isConnected||$('workspace').hidden)return;
   if(review.locked){
    await mediaList();
    message('編集ロック中です．');
    return;
   }
   const frame=media?.media_id===item.media_id?index:0;
   videoEditor.open({projectId,media:item,mapping,frame});
  }finally{btn.disabled=!allowed;}
 });
 btn.className='media-edit';
 btn.title=item.locked?'編集ロック中':!uiRights.edit?'編集権限が必要です':item.frame_count<2?'編集できるフレームがありません':'動画編集';
 btn.setAttribute('aria-label',item.name+' 動画編集');
 btn.disabled=!allowed;
 btn.append(mediaActionIcon('M8 6a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM8 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM7.5 8l12 12M7.5 16 20 3'));
 return btn;
}

function videoLockButton(item){
 const label=item.locked?'ロックを解除':'編集をロック';
 const btn=button('',async()=>{
  if(btn.disabled)return;
  const projectId=project.id;
  btn.disabled=true;
  try{
   if(!await flush()||project.id!==projectId)return;
   await api(`/projects/${projectId}/media/${item.media_id}/lock`,{locked:!item.locked});
   if(project.id!==projectId)return;
   if(media?.media_id===item.media_id){
    samReset();
    await refreshReview();
   }
   await mediaList();
   message(item.locked?'編集ロックを解除しました．':'編集をロックしました．');
  }finally{btn.disabled=!uiRights.manage;}
 });
 btn.className='media-lock';
 btn.title=uiRights.manage?label:(item.locked?'編集ロック中':'編集ロックなし');
 btn.setAttribute('aria-label',item.name+' '+btn.title);
 btn.setAttribute('aria-pressed',String(Boolean(item.locked)));
 btn.disabled=!uiRights.manage;
 btn.append(mediaActionIcon(item.locked?'M7 10V7a5 5 0 0 1 10 0v3M5 10h14v11H5z':'M7 10V7a5 5 0 0 1 9-3M5 10h14v11H5z'));
 return btn;
}

function classRow(c){const row=document.createElement('div');row.className='classRow';const value=document.createElement('input');value.type='number';value.min=1;value.max=65533;value.value=c.value;value.className='classNumber';const name=document.createElement('input');name.value=c.name;name.placeholder='クラス名';const color=document.createElement('input');color.type='color';color.value=c.color;row.append(value,name,color,button('除く',()=>row.remove()));$('classRows').append(row);}
$('settingsBtn').onclick=run(async()=>{if(!await flush())return;const members=await api(`/projects/${project.id}/members`);$('editProjectName').value=project.name;$('editProjectDescription').value=project.description;$('editProjectDescription').parentElement.dataset.value=project.description;$('memberList').textContent=members.map(m=>`${m.user_id}：${m.role}`).join(' / ');$('settingsDialog').showModal();});
$('editProjectDescription').addEventListener('input', ({currentTarget})=>{
 currentTarget.parentElement.dataset.value=currentTarget.value;
});
$('settingsForm').onsubmit=run(async e=>{e.preventDefault();await api(`/projects/${project.id}/settings`,{name:$('editProjectName').value,description:$('editProjectDescription').value});project.name=$('editProjectName').value;project.description=$('editProjectDescription').value;message('設定を保存しました．');});
$('memberForm').onsubmit=run(async e=>{e.preventDefault();const role=$('memberRole').value;await api(`/projects/${project.id}/members`,{user_id:$('memberId').value,role:role==='remove'?null:role});if(role!=='remove')await api(`/projects/${project.id}/permissions`,{user_id:$('memberId').value,enabled:$('memberExport').checked});message('参加者を更新しました．');});
$('addClass').onclick=()=>classRow({value:Math.max(0,...Array.from($('classRows').children).map(r=>Number(r.children[0].value)))+1,name:'',color:'#008800'});
$('saveClasses').onclick=run(async()=>{const definitions=Array.from($('classRows').children).map(r=>({value:Number(r.children[0].value),name:r.children[1].value,color:r.children[2].value}));await api(`/projects/${project.id}/classes`,{classes:definitions});sets=await api(`/projects/${project.id}/classes`);setId=sets.at(-1).id;updateSets();if(classes)changed();message('クラス定義を保存しました．');});
for(const b of document.querySelectorAll('.closeDialog'))b.onclick=()=>b.closest('dialog').close();
$('passwordBtn').onclick=()=>{$('passwordForm').reset();$('passwordDialog').showModal();};
$('passwordForm').onsubmit=run(async e=>{e.preventDefault();await api('/password',{old:$('oldPassword').value,password:$('changedPassword').value});$('passwordDialog').close();$('passwordForm').reset();await start();});

async function users(){if(!await flush())return;const rows=await api('/users');show('users');$('userRows').replaceChildren();for(const u of rows){const tr=document.createElement('tr'),name=document.createElement('td');name.textContent=`${u.display_name} (${u.username||'未設定'}) ${u.id}`;tr.append(name);for(const key of ['active','system_admin','can_create_projects']){const td=document.createElement('td'),c=document.createElement('input');c.type='checkbox';c.checked=!!u[key];c.onchange=run(async()=>{try{await api('/users/'+u.id,{[key]:c.checked});}catch(e){c.checked=!c.checked;throw e;}});td.append(c);tr.append(td);}$('userRows').append(tr);}}
$('usersBtn').onclick=run(users);$('userForm').onsubmit=run(async e=>{e.preventDefault();await api('/users',{display_name:$('newName').value,username:$('newUsername').value,password:$('newPassword').value});$('newPassword').value='';await users();});
async function load(m,n){if(loading||!await flush())return;if(loading)return;loading=true;try{const p=project.id;const prefix=`/projects/${p}/media/${m.media_id}/frames/${n}`;const result=await api(prefix+'/mask');const image=new Image();image.src='/api'+prefix+'/image';await image.decode();if(mappingKey!==p+'/'+m.media_id){frameMappings=await api(`/projects/${p}/media/${m.media_id}/mapping`);mappingKey=p+'/'+m.media_id;}media=m;index=n;points=[];candidate=null;revision=result.revision;classes=new Uint16Array(result.classes||m.width*m.height);owners=new Uint32Array(result.owners||m.width*m.height);objects=result.objects;img=image;if(result.class_set)setId=result.class_set;updateSets();history=[];future=[];$('frame').value=n;$('timeline').max=m.frame_count-1;$('timeline').value=n;$('trackEnd').value=m.frame_count-1;$('frameInfo').textContent=`/ ${m.frame_count-1}　元フレーム ${n}　${frameMappings[n]?.pts===null?'PTS未取得':(frameMappings[n]?.pts??n/m.fps).toFixed(3)+'秒'} 元媒体 ${frameMappings[n]?.source_media.slice(0,8)} 元f ${frameMappings[n]?.source_index}`;$('saveStatus').textContent=revision?'保存済み':'未編集';fit();}finally{loading=false;}}
const canvas=$('canvas'),ctx=canvas.getContext('2d');const overlay=document.createElement('canvas');
function fit(){
 const stage=$('imageStage'),title=$('assetTitle');
 const name=media?.name||'';
 title.hidden=!name;
 title.textContent=name;
 title.title=name;
 const controlsHeight=stage.querySelector('.frame-navigation').getBoundingClientRect().height;
 const available=Math.max(1,stage.clientHeight-controlsHeight-title.getBoundingClientRect().height);
 $('canvasView').style.height=Math.max(1,Math.floor(img?Math.min(available,stage.clientWidth*img.height/img.width):available))+'px';
 if(img){scale=Math.min(canvas.clientWidth/img.width,canvas.clientHeight/img.height);ox=(canvas.clientWidth-img.width*scale)/2;oy=(canvas.clientHeight-img.height*scale)/2;}draw();
}
function draw(){
 canvas.width=canvas.clientWidth;
 canvas.height=canvas.clientHeight;
 if(!img)return;
 const w=img.width,h=img.height;
 ctx.drawImage(img,ox,oy,w*scale,h*scale);
 if(!classes||!$('visible').checked)return;
 overlay.width=w;overlay.height=h;
 const oc=overlay.getContext('2d'),image=oc.createImageData(w,h);
 const colors=new Map([[65534,[153,153,153]],[65535,[17,17,17]]]);
 for(const label of sets.find(s=>s.id===setId)?.classes||[]){
  const color=Number.parseInt(label.color.slice(1),16);
  colors.set(label.value,[color>>16,(color>>8)&255,color&255]);
 }
 const fallback=[119,119,119],confirmedOutline=[226,106,31];
 for(let i=0;i<classes.length;i++){
  const label=classes[i];
  if(!label)continue;
  const owner=owners?.[i],x=i%w;
  const outline=owner&&(x===0||x===w-1||owners[i-1]!==owner||owners[i+1]!==owner||owners[i-w]!==owner||owners[i+w]!==owner);
  const color=outline?confirmedOutline:colors.get(label)||fallback;
  const pixel=i*4;
  image.data[pixel]=color[0];
  image.data[pixel+1]=color[1];
  image.data[pixel+2]=color[2];
  image.data[pixel+3]=outline?255:115;
 }
 oc.putImageData(image,0,0);
 const smoothing=ctx.imageSmoothingEnabled;
 ctx.imageSmoothingEnabled=false;
 ctx.drawImage(overlay,ox,oy,w*scale,h*scale);
 ctx.imageSmoothingEnabled=smoothing;
}
function changed(){dirty=true;$('saveStatus').textContent='未保存';clearTimeout(timer);timer=setTimeout(()=>run(flush)(),700);draw();}
function point(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left-ox)/scale,(e.clientY-r.top-oy)/scale];}
function paint(x,y,value){const radius=Number($('size').value)/2;for(let j=Math.max(0,Math.floor(y-radius));j<Math.min(img.height,y+radius);j++)for(let i=Math.max(0,Math.floor(x-radius));i<Math.min(img.width,x+radius);i++)if((i-x)**2+(j-y)**2<=radius**2){const k=j*img.width+i;classes[k]=value;owners[k]=0;}}
const PAN_HOLD_MS=100, DRAG_THRESHOLD=5;
let canvasGesture=null, pendingStroke=null;

function isDrawingTool(tool){
 return tool==='brush'||tool==='erase';
}

function strokeStillCurrent(gesture){
 return gesture.image===img&&gesture.mask===classes&&!loading&&!samApplying&&samEditable();
}

function paintTo(gesture, next){
 const [x,y]=gesture.last;
 const distance=Math.hypot(next[0]-x,next[1]-y);
 const steps=Math.max(1,Math.ceil(distance/Math.max(1,Number($('size').value)/4)));
 for(let step=1;step<=steps;step++){
  paint(x+(next[0]-x)*step/steps,y+(next[1]-y)*step/steps,gesture.value);
 }
 gesture.last=next;
}

async function startStroke(gesture){
 if(!strokeStillCurrent(gesture))return;
 if(!setId||(gesture.tool==='brush'&&$('classValue').value==='')){
  message('先にラベルを追加して選択してください．');
  return;
 }
 gesture.mode='stroke';
 gesture.value=gesture.tool==='erase'?0:Number($('classValue').value);
 pendingStroke=gesture;
 try{
  if(!await markEditing()||!strokeStillCurrent(gesture))return;
  history.push([classes.slice(),owners.slice()]);
  if(history.length>20)history.shift();
  future=[];
  paint(...gesture.last,gesture.value);
  for(const next of gesture.path)paintTo(gesture,next);
  gesture.path=[];
  gesture.started=true;
  if(gesture.released)changed();
  else draw();
 }finally{
  if(pendingStroke===gesture)pendingStroke=null;
 }
}

canvas.onpointerdown=e=>{
 if(!img||!classes||loading||canvasGesture||pendingStroke||![0,1].includes(e.button))return;
 if(e.button===1){
  e.preventDefault();
  if(isDrawingTool(activeTool))return;
 }
 const immediatePan=e.button===1||activeTool==='pan';
 canvasGesture={
  id:e.pointerId,tool:activeTool,mode:immediatePan?'pan':'tap',
  image:img,mask:classes,downTime:e.timeStamp,x:e.clientX,y:e.clientY,
  last:point(e),path:[],startEvent:e,
 };
 canvas.setPointerCapture(e.pointerId);
 if(immediatePan)canvas.classList.add('is-panning');
};

canvas.onpointermove=e=>{
 const gesture=canvasGesture;
 if(!gesture||gesture.id!==e.pointerId||gesture.image!==img||loading)return;
 if(gesture.mode==='tap'){
  if(Math.hypot(e.clientX-gesture.x,e.clientY-gesture.y)<DRAG_THRESHOLD)return;
  if(isDrawingTool(gesture.tool)){
   gesture.path.push(point(e));
   gesture.authorization=run(()=>startStroke(gesture))();
   return;
  }
  if(e.timeStamp-gesture.downTime<PAN_HOLD_MS){
   gesture.mode='swipe';
   return;
  }
  gesture.mode='pan';
  canvas.classList.add('is-panning');
 }
 if(gesture.mode==='pan'){
  ox+=e.clientX-gesture.x;
  oy+=e.clientY-gesture.y;
  gesture.x=e.clientX;
  gesture.y=e.clientY;
  draw();
 }else if(gesture.mode==='stroke'){
  if(!strokeStillCurrent(gesture))return;
  const next=point(e);
  if(gesture.started){paintTo(gesture,next);draw();}
  else gesture.path.push(next);
 }
};

function finishCanvasGesture(e,cancelled=false){
 const gesture=canvasGesture;
 if(!gesture||gesture.id!==e.pointerId)return;
 canvasGesture=null;
 canvas.classList.remove('is-panning');
 gesture.released=true;
 if(gesture.image!==img||loading)return;
 if(gesture.mode==='stroke'&&gesture.started){changed();return;}
 if(cancelled||gesture.mode!=='tap'||gesture.tool!==activeTool)return;
 if(['positive','negative'].includes(gesture.tool)){
  if(e.timeStamp-gesture.downTime<PAN_HOLD_MS)samAddPoint(gesture.startEvent);
 }
 else if(isDrawingTool(gesture.tool))gesture.authorization=run(()=>startStroke(gesture))();
}

canvas.onpointerup=e=>finishCanvasGesture(e);
canvas.onpointercancel=canvas.onlostpointercapture=e=>finishCanvasGesture(e,true);
canvas.addEventListener('wheel',e=>{if(!e.ctrlKey||!img)return;e.preventDefault();const p=point(e),r=canvas.getBoundingClientRect();scale=Math.max(.02,Math.min(20,scale*Math.exp(-e.deltaY*.002)));ox=e.clientX-r.left-p[0]*scale;oy=e.clientY-r.top-p[1]*scale;draw();},{passive:false});
async function flush(){
 if(canvasGesture?.mode==='stroke')finishCanvasGesture({pointerId:canvasGesture.id});
 if(pendingStroke)await pendingStroke.authorization;
 clearTimeout(timer);if(dirty&&!await presencePromise)return false;if(saving)await saving;if(!dirty||!media)return true;if(!setId){message('クラス定義を作成してください．');return false;}const generation=classes.slice(),ownerCopy=owners.slice(),p=project.id,m=media.media_id,n=index;const payload={width:media.width,height:media.height,classes:Array.from(generation),owners:Array.from(ownerCopy),objects,class_set:setId,expected_revision:revision,edit_generation:editGeneration};saving=(async()=>{try{$('saveStatus').textContent='保存中…';const r=await api(`/projects/${p}/media/${m}/frames/${n}/mask`,payload);revision=r.revision;dirty=!generation.every((v,i)=>v===classes[i])||!ownerCopy.every((v,i)=>v===owners[i])||setId!==payload.class_set;$('saveStatus').textContent=dirty?'未保存':'保存済み';if(dirty)timer=setTimeout(()=>run(flush)(),700);return !dirty;}catch(e){$('saveStatus').textContent='保存失敗・未保存';message(e.message+' 編集内容は画面に保持しています．');return false;}finally{saving=null;}})();return saving;}
function undo(redo=false){const from=redo?future:history,to=redo?history:future;if(!from.length)return;to.push([classes.slice(),owners.slice()]);[classes,owners]=from.pop();changed();} $('undo').onclick=()=>undo();$('redo').onclick=()=>undo(true);
async function move(delta){if(media)await load(media,Math.max(0,Math.min(media.frame_count-1,index+delta)));}
$('previous').onclick=run(()=>move(-Number($('step').value)||0));$('next').onclick=run(()=>move(Number($('step').value)||0));$('frame').onchange=run(()=>media&&load(media,Math.max(0,Math.min(media.frame_count-1,Math.trunc(Number($('frame').value))))));
document.addEventListener('keydown',e=>{if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)||e.target.isContentEditable||document.querySelector('dialog[open]')||$('workspace').hidden)return;const k=e.key.toLowerCase();if(k==='f'&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&!e.repeat){e.preventDefault();run(samConfirm)();return;}if(k==='t'&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&!e.repeat){e.preventDefault();run(startTracking)();return;}if((k==='a'||k==='d')&&!e.altKey){e.preventDefault();run(()=>move((k==='a'?-1:1)*(e.ctrlKey?1:Math.max(1,Number($('step').value)))))();}if(k==='z'&&(e.ctrlKey||e.metaKey)){e.preventDefault();undo(e.shiftKey);}});
$('visible').oninput=()=>draw();$('fit').onclick=fit;new ResizeObserver(()=>draw()).observe($('canvasView'));new ResizeObserver(fit).observe($('imageStage'));window.addEventListener('beforeunload',e=>{if(dirty||saving){e.preventDefault();e.returnValue='';}});run(start)();

const baseDraw=draw;draw=function(){
 baseDraw();if(!img)return;
 if(candidate&&$('visible').checked){
  const oc=document.createElement('canvas');oc.width=img.width;oc.height=img.height;
  const cc=oc.getContext('2d'),d=cc.createImageData(img.width,img.height),values=candidate.classes,w=img.width,h=img.height;
  for(let i=0;i<values.length;i++){
   if(!values[i])continue;
   const x=i%w,y=Math.floor(i/w),edge=x===0||x===w-1||y===0||y===h-1||!values[i-1]||!values[i+1]||!values[i-w]||!values[i+w];
   d.data[i*4]=22;d.data[i*4+1]=197;d.data[i*4+2]=74;d.data[i*4+3]=edge?255:48;
  }
  cc.putImageData(d,0,0);const smoothing=ctx.imageSmoothingEnabled;ctx.imageSmoothingEnabled=false;ctx.drawImage(oc,ox,oy,img.width*scale,img.height*scale);ctx.imageSmoothingEnabled=smoothing;

 }
 for(const [x,y,label] of points){ctx.beginPath();ctx.arc(ox+x*scale,oy+y*scale,6,0,Math.PI*2);ctx.fillStyle=label?'white':'black';ctx.fill();ctx.strokeStyle=label?'black':'white';ctx.lineWidth=2;ctx.stroke();ctx.fillStyle=label?'black':'white';ctx.font='11px sans-serif';ctx.fillText(label?'+':'−',ox+x*scale-3,oy+y*scale+4);}
};
$('timeline').onchange=run(()=>media&&load(media,Number($('timeline').value)));
// 点指定 → 自動推論・表示 → ラベル確定 → 追跡．下書きは採用まで保存しない．
function samEditable(){return !!media&&canEdit&&!oldView&&!reviewData?.locked;}
function samKey(){return project&&media?`${project.id}/${media.media_id}/${index}/${setId}/${$('classValue').value}`:'';}
function samMatches(task){return !!task&&task.epoch===samEpoch&&task.key===samKey()&&task.user===user?.id&&!$('workspace').hidden;}
function samRunning(task){return task&&['queued','running','cancel_requested','submitting'].includes(task.state);}
function samSeedHere(){return !!samSeed&&samSeed.project===project?.id&&samSeed.media===media?.media_id&&samSeed.user===user?.id;}
function samControls(){
 if(samTracking&&samTracking.user!==user?.id)samTracking=null;
 const editable=samEditable(),previewBusy=!!(samRunning(samPreview)||samPreview?.fetching),busy=previewBusy||samApplying,tracking=!!samTracking;
 const foreground=candidate?.classes.some(v=>v!==0);
 $('applyCandidate').disabled=!editable||busy||!foreground||!samMatches(samPreview)||samPreview.state!=='completed';
 $('track').disabled=!editable||busy||!!tracking||!samSeedHere()||loading||dirty||media.frame_count<2||samSeed.index>=media.frame_count-1;
 $('track').title=$('track').disabled?'輪郭を「ラベル確定」すると，確定元から追跡できます．':`フレーム ${samSeed.index} の確定位置から追跡 T`;
 for(const id of ['positiveTool','negativeTool'])$(id).disabled=!editable||samApplying||tracking;
 $('brushTool').disabled=!editable||samApplying||!setId||$('classValue').value==='';$('eraserTool').disabled=!editable||samApplying||!setId;
 $('clearMask').disabled=!editable||samApplying||loading||tracking||!setId||!classes||(!classes.some(v=>v!==0)&&!points.length&&!candidate);
 $('panTool').setAttribute('aria-pressed',String(activeTool==='pan'));
 $('brushTool').setAttribute('aria-pressed',String(activeTool==='brush'));$('eraserTool').setAttribute('aria-pressed',String(activeTool==='erase'));

 for(const id of ['classValue','classSet']){const disabled=!editable||samApplying;if($(id).disabled!==disabled)$(id).disabled=disabled;}
 $('positiveTool').setAttribute('aria-pressed',String(activeTool==='positive'));$('negativeTool').setAttribute('aria-pressed',String(activeTool==='negative'));
 const showBusy=!!media&&(previewBusy||tracking||samApplying);$('samBusy').hidden=!showBusy;$('canvasView').setAttribute('aria-busy',String(showBusy));$('samBusyText').textContent=samApplying?'ラベルを保存しています…':tracking?'SAMで追跡しています…':'SAM推論中…';
 $('cancelJob').hidden=!samRunning(samPreview)&&!tracking;
 const trackingHint=tracking?'後続フレームを追跡中…':samSeedHere()?`追跡元：フレーム ${samSeed.index}`:'';
 $('samFlowHint').textContent=trackingHint;
 $('samFlowHint').hidden=!trackingHint;
}
function samCancelPreview(task){if(task?.job){if(samRunning(task))return api(`/projects/${task.project}/jobs/${task.job}/cancel`,{}).catch(e=>message(e.message));if(task.state==='completed')return api(`/projects/${task.project}/jobs/${task.job}/discard`,{frames:[task.index]}).catch(e=>message(e.message));}return Promise.resolve();}
function samReset({keepSeed=false}={}){
 clearTimeout(samTimer);samEpoch++;samRecoveryPending=false;const previous=samPreview;samPreview=null;if(!keepSeed)samSeed=null;candidate=null;points=[];
 samCancelPreview(previous);samControls();draw();
}
function samAddPoint(e){
 if(!samEditable()||samApplying||samTracking)return;
 const [x,y]=point(e);if(x<0||y<0||x>=img.width||y>=img.height)return;
 const cls=Number($('classValue').value);if(!setId||cls<1||cls>65533){message('囲む対象のラベルを選択してください．');return;}
 const positive=activeTool==='positive';if(!positive&&!points.some(p=>p[2]===1)){message('まず「対象を指定」で対象の内側をクリックしてください．');return;}
 if(points.length>=100){message('指定点は100個までです．「クリア」で指定し直せます．');return;}
 if(samSeed){points=[];samSeed=null;}
 points.push([x,y,positive?1:0]);const previous=samPreview;samEpoch++;candidate=null;
 const task={epoch:samEpoch,key:samKey(),project:project.id,media:media.media_id,index,classSet:setId,classValue:cls,user:user.id,points:points.map(p=>p.slice()),model:SAM_MODEL,object:samPreview?.key===samKey()?samPreview.object:null,state:'submitting'};
 samPreview=task;samCancelPreview(previous);clearTimeout(samTimer);draw();samControls();
 samTimer=setTimeout(()=>run(()=>samSubmitPreview(task))(),100);
}
async function samSubmitPreview(task){
 try{
  if(!samMatches(task)||!await flush())return;
  if(!samMatches(task))return;
  const d={media_id:task.media,class_set:task.classSet,class_value:task.classValue,model:task.model,points:task.points,start:task.index,end:task.index,step:1};if(task.object)d.object_id=task.object;
  const r=await api(`/projects/${task.project}/jobs`,d);task.job=r.id;task.state='queued';
  if(!samMatches(task)){await samCancelPreview(task);return;}
  selectedJob=r.id;jobDetails=null;message('SAM推論中…');await pollJobs();
 }catch(e){if(samMatches(task)){task.state='failed';message('SAM推論に失敗しました．'+e.message);}}
 finally{if(samMatches(task)&&task.state==='submitting')task.state='failed';samControls();}
}
async function samShowPreview(task,detail){
 if(!samMatches(task)||candidate||task.fetching||task.state!=='completed')return;
 const row=detail.candidates.find(c=>c.frame_index===index&&c.state==='pending');if(!row)return;
 task.fetching=true;samControls();
 try{const result=await api(`/projects/${task.project}/jobs/${task.job}/candidates/${task.index}`);if(!samMatches(task))return;candidate=result;task.object=detail.object_id;draw();message(result.classes.some(v=>v!==0)?'輪郭を表示しました．':'対象が見つかりませんでした．対象の内側を追加で指定してください．');}
 finally{task.fetching=false;samControls();}
}
async function pollJobs(){
 if(!project||$('workspace').hidden||samPollBusy)return;samPollBusy=true;
 const p=project.id;
 try{
  const list=await api(`/projects/${p}/jobs`);if(project?.id!==p)return;
  const job=list.find(j=>j.id===selectedJob);
  if(job){
   const jid=selectedJob,detail=await api(`/projects/${p}/jobs/${jid}`);if(project?.id!==p||selectedJob!==jid)return;jobDetails=detail;
   const names={queued:'推論待ち',running:'推論中',completed:'推論完了',failed:'推論失敗',cancelled:'中止済み',cancel_requested:'中止中'};
   $('jobState').textContent=`${names[job.state]||job.state} ${Math.round(job.progress*100)}%${job.error?' / '+job.error:''}`;
   if(samPreview?.job===jid&&samMatches(samPreview)){samPreview.state=job.state;if(job.state==='completed')await samShowPreview(samPreview,detail);}
  }
  if(samTracking&&samTracking.user===user?.id){
   const task=samTracking,trackJob=task.project===p?list.find(j=>j.id===task.job):(task.job?await api(`/projects/${task.project}/jobs/${task.job}`):null);
   if(trackJob){
    if(trackJob.state==='completed')await samFinishTracking(task);
    else if(['failed','cancelled'].includes(trackJob.state)){samTracking=null;message('追跡を完了できませんでした．'+(trackJob.error||'中止しました．'));}
   }
  }
  if(samRecoveryPending&&!samPreview&&!samTracking&&!samSeedHere()&&!dirty&&!saving&&!loading&&samEditable()){samRecoveryPending=false;await samRecover(list);}
 }finally{samPollBusy=false;samControls();}
}
setInterval(()=>{if(user&&project&&!$('workspace').hidden)run(pollJobs)();},500);
async function samConfirm(){
 if($('applyCandidate').disabled||!samPreview||!candidate)return;
 const task=samPreview,epoch=samEpoch;if(!await flush()||!samMatches(task))return;
 samApplying=true;samControls();
 try{
  const result=await api(`/projects/${task.project}/jobs/${task.job}/apply`,{frames:[task.index]});
  if(!samMatches(task))return;
  const seed={...task,revision:result.revisions[String(task.index)]};
  await samLoadBase(media,index);
  if(samEpoch!==epoch||samKey()!==task.key)return;
  samSeed=seed;samPreview=null;points=[];candidate=null;draw();message('ラベルを確定して保存しました．後続フレームへは T で追跡できます．');
 }catch(e){message('ラベルの保存に失敗しました．'+e.message);}
 finally{samApplying=false;samControls();}
}
async function startTracking(){
 if($('track').disabled){message('先に現在フレームの輪郭を「ラベル確定」してください．');return;}
 const seed=samSeed;if(!await flush()||samSeed!==seed||!samSeedHere())return;
 const end=Number($('trackEnd').value),step=Number($('trackStep').value);
 if(!Number.isInteger(end)||end<=seed.index||end>=media.frame_count||!Number.isInteger(step)||step<1||step>1000)throw Error('追跡の終了フレームと処理間隔を確認してください．');
 if(Math.floor((end-seed.index)/step)<1)throw Error('処理間隔を小さくして，後続フレームを追跡対象に含めてください．');
 if(seed.model==='sam3'&&Math.floor((end-seed.index)/step)+1>96)throw Error('SAMは1回96フレームまでです．終了位置または処理間隔を調整してください．');
 const task={...seed,job:null,finishing:false};samTracking=task;samControls();
 try{
  const r=await api(`/projects/${seed.project}/jobs`,{media_id:seed.media,class_set:seed.classSet,class_value:seed.classValue,object_id:seed.object,model:seed.model,points:seed.points,start:seed.index,end,step,seed_revision:seed.revision});task.job=r.id;selectedJob=r.id;jobDetails=null;message('後続フレームへの追跡を開始しました．完了すると自動保存します．');await pollJobs();
 }catch(e){samTracking=null;if(e.message.includes('追跡元'))samSeed=null;throw e;}finally{samControls();}
}
async function samFinishTracking(task){
 if(task.finishing)return;task.finishing=true;
 try{
  const detail=await api(`/projects/${task.project}/jobs/${task.job}`),frames=detail.candidates.filter(c=>c.state==='pending'&&c.frame_index>task.index).map(c=>c.frame_index);
  // 確定した開始フレームは再保存しない．後続だけを既存の認可・親Revision照合で一括確定する．
  if(frames.length)await api(`/projects/${task.project}/jobs/${task.job}/apply`,{frames});
  const start=detail.candidates.filter(c=>c.state==='pending'&&c.frame_index===task.index).map(c=>c.frame_index);if(start.length)await api(`/projects/${task.project}/jobs/${task.job}/discard`,{frames:start});
  if(samTracking!==task)return;samTracking=null;
  if(project?.id===task.project&&media?.media_id===task.media&&index>task.index&&!dirty&&!samPreview){await load(media,index);}
  message(`後続 ${frames.length}フレームへ追跡し，保存しました．${detail.request.actual_end<detail.request.requested_end?'動画のつなぎ目で停止しました．':''}`);
 }catch(e){if(samTracking===task)samTracking=null;message('追跡結果を保存できませんでした．結果は推論履歴に残っています．'+e.message);}
 finally{task.finishing=false;samControls();}
}
$('applyCandidate').onclick=run(samConfirm);$('track').onclick=run(startTracking);
$('cancelJob').onclick=run(async()=>{const task=samTracking||samPreview;if(!task)return;if(task.job)await api(`/projects/${task.project}/jobs/${task.job}/cancel`,{});if(task===samTracking)samTracking=null;else samReset();message('推論・追跡を中止しました．');samControls();});
// The screen has no model/identity/history controls. Restore only this user's
// most recent unfinished work when a media item is explicitly opened again.
async function samRecover(list){
 const epoch=samEpoch,p=project.id,mid=media.media_id,n=index,uid=user.id;
 const current=()=>samEpoch===epoch&&project?.id===p&&media?.media_id===mid&&index===n&&user?.id===uid&&!samPreview&&!samTracking&&!dirty&&!saving;
 for(const row of list.filter(j=>j.user_id===uid&&j.media_id===mid&&j.model===SAM_MODEL&&['queued','running','completed'].includes(j.state)).slice(0,10)){
  const detail=await api(`/projects/${p}/jobs/${row.id}`);if(!current())return;
  const start=detail.request.indices[0],item=detail.candidates.find(c=>c.frame_index===n);
  const task={epoch:samEpoch,key:samKey(),project:p,media:mid,index:start,classSet:detail.class_set,classValue:detail.class_value,user:uid,points:detail.request.points.map(v=>v.slice()),model:SAM_MODEL,object:detail.object_id,state:detail.state,job:row.id};
  if(detail.request.indices.length>1){
   const source=detail.request.seed_revision||detail.request.parents[String(start)];if(!source)continue;
   // The server rechecks the immutable source and every destination on apply.
   if(start===n&&source!==revision)continue;
   samSeed={...task,revision:source};selectedJob=row.id;jobDetails=detail;
   if(['queued','running'].includes(detail.state)||detail.candidates.some(c=>c.state==='pending'&&c.frame_index>start)){
    samTracking={...task,finishing:false};message('前回の追跡処理を再開しています．');
   }
   samControls();return;
  }
  if(start!==n)continue;
  if(item?.state==='applied'&&item.applied_revision===revision){samSeed={...task,revision};selectedJob=row.id;samControls();return;}
  if((item?.state==='pending'||['queued','running'].includes(detail.state))&&detail.request.parents[String(n)]===revision){
   if(!sets.some(s=>s.id===detail.class_set&&s.classes.some(c=>c.value===detail.class_value)))continue;
   setId=detail.class_set;updateSets();$('classValue').value=String(detail.class_value);palette();task.key=samKey();
   samPreview=task;points=task.points.map(v=>v.slice());selectedJob=row.id;jobDetails=detail;await samShowPreview(task,detail);samControls();return;
  }
 }
}
const videoEditor=setupVideoEditor({api,onSaved:async()=>{
 await mediaList();
 message('編集版を作成しました．');
}});

let reviewData=null,editGeneration=-1,presencePromise=Promise.resolve(true);
async function markEditing(){if(!media)return true;const p=project.id,m=media.media_id;presencePromise=api(`/projects/${p}/media/${m}/presence`,{dirty:true}).then(r=>{editGeneration=r.generation;return true;}).catch(e=>{message(e.message);return false;});return presencePromise;}
const changedBase=changed;changed=function(){markEditing();changedBase();};
const undoBase=undo;undo=async function(redo=false){if(!await markEditing())return;undoBase(redo);};
const loadBase=load;load=async function(m,n){await loadBase(m,n);if(media)await refreshReview();};
async function refreshReview(){if(!media)return;reviewData=await api(`/projects/${project.id}/media/${media.media_id}/review`);$('reviewState').textContent=(reviewData.state==='approved'?'確認済み・編集ロック':reviewData.locked?'編集ロック':'未確認')+` / 対象 ${reviewData.targets.length}枚，確認 ${reviewData.confirmed}枚，作業世代 ${reviewData.generation}`;}
$('makeTargets').onclick=run(async()=>{if(!media||!await flush())return;await api(`/projects/${project.id}/media/${media.media_id}/review-targets`,{class_set:setId,stride:Number($('reviewStride').value)});await refreshReview();});
async function confirmFrame(empty){if(!media||!await flush())return;if(!revision){if(!empty)throw Error('先にアノテーションを保存してください．');dirty=true;await markEditing();if(!await flush())return;}await api(`/projects/${project.id}/media/${media.media_id}/frames/${index}/review`,{expected_revision:revision,no_target:empty});await refreshReview();message('現在のRevisionを確認記録に保存しました．');}
$('reviewFrame').onclick=run(()=>confirmFrame(false));$('reviewEmpty').onclick=run(()=>confirmFrame(true));
$('resolveUndecided').onclick=run(async()=>{if(!media||!revision||!await flush())return;await api(`/projects/${project.id}/media/${media.media_id}/frames/${index}/resolve-undecided`,{expected_revision:revision});await load(media,index);message('未判定領域を明示的に背景へ変換しました．改めて確認してください．');});
$('approveMedia').onclick=run(async()=>{if(!media||!await flush())return;await api(`/projects/${project.id}/media/${media.media_id}/approve`,{});await refreshReview();await mediaList();message('確認済み版を固定し，媒体全体を編集ロックしました．');});
$('reeditRequest').onclick=run(async()=>{if(!media)return;const reason=prompt('再編集の理由');if(!reason)return;await api(`/projects/${project.id}/media/${media.media_id}/reedit`,{reason});await refreshReview();message('再編集を申請しました．');});
$('acceptReedit').onclick=run(async()=>{await refreshReview();const pending=reviewData.requests.filter(r=>r.status==='pending');if(!pending.length)throw Error('未処理の申請がありません．');await api(`/projects/${project.id}/reedit/${pending[0].id}/accept`,{});await refreshReview();await mediaList();message('新しい未確認の作業世代を開始しました．確認対象を改めて作成してください．');});
$('discardUnsaved').onclick=run(async()=>{if(!media||!confirm('このタブの未保存変更を破棄しますか？'))return;clearTimeout(timer);if(saving)await saving;await api(`/projects/${project.id}/media/${media.media_id}/presence`,{dirty:false});dirty=false;presencePromise=Promise.resolve(true);await load(media,index);});
$('reviewHistory').onclick=run(async()=>{await refreshReview();const box=$('historyContent');box.replaceChildren();for(const version of reviewData.versions){box.append(button('確認済み版 '+version.id.slice(0,8)+' '+new Date(version.approved*1000).toLocaleString(),async()=>{const v=await api(`/projects/${project.id}/approved/${version.id}`);for(const row of v.snapshot){box.append(button(`旧版 f${row.frame_index} ${row.no_target?'対象なし':''} 確認者 ${row.reviewer}`,async()=>{if(!await flush())return;await load(media,row.frame_index);const old=await api(`/projects/${project.id}/media/${media.media_id}/frames/${row.frame_index}/revisions/${row.revision_id}`);classes=new Uint16Array(old.classes);owners=new Uint32Array(old.owners);setId=old.class_set;updateSets();draw();$('historyDialog').close();message('旧確認済み版を参照中（再読込で作業版へ戻る）');activeTool='pan';oldView=true;samControls();}));}}));}for(const r of await api(`/projects/${project.id}/review-history`)){const line=document.createElement('p');line.textContent=`f${r.frame_index} / ${r.revision_id.slice(0,8)} / ${r.no_target?'対象なし':'対象あり'} / ${r.reviewer}`;box.append(line);}$('historyDialog').showModal();});
let oldView=false;const markBase=markEditing;markEditing=async function(){if(oldView){message('旧確認済み版の参照中です．保存結果を再読込して作業版へ戻ってください．');return false;}return markBase();};const workLoad=load;load=async function(m,n){await workLoad(m,n);oldView=false;};
async function exportHistory(){if(!project)return;const rows=await api(`/projects/${project.id}/exports`);$('exportHistory').replaceChildren();for(const row of rows){const line=document.createElement('p');line.textContent=`${row.format} ${row.state} ${Math.round(row.progress*100)}% ${row.error||''} ${row.report||''}`;if(row.state==='completed'){const a=document.createElement('a');a.href=`/api/projects/${project.id}/exports/${row.id}/download`;a.textContent='ZIPをダウンロード';line.append(' ',a);}$('exportHistory').append(line);}}
$('exportOpen').onclick=run(async()=>{if(!project)throw Error('出力対象のプロジェクトを開いてください．');$('exportProject').textContent=project.name;const rows=await api(`/projects/${project.id}/approved`);$('exportVersions').replaceChildren();for(const v of rows){const label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.value=v.id;check.dataset.frames=v.frames;label.append(check,`${v.name} / ${v.id.slice(0,8)} / ${v.frames}枚`);$('exportVersions').append(label);}await exportHistory();$('exportDialog').showModal();});
$('exportVersions').onchange=()=>{const selected=Array.from($('exportVersions').querySelectorAll('input:checked'));$('exportCount').textContent=`${selected.length}版 / ${selected.reduce((sum,e)=>sum+Number(e.dataset.frames),0)}枚`;};
$('startExport').onclick=run(async()=>{const versions=Array.from($('exportVersions').querySelectorAll('input:checked')).map(i=>i.value);await api(`/projects/${project.id}/exports`,{versions,format:$('exportFormat').value,allow_lossy:$('allowLossy').checked});await exportHistory();});setInterval(()=>{if($('exportDialog').open)run(exportHistory)();},1500);
$('backupOpen').onclick=run(async()=>{const status=await api('/admin/backups');$('backupState').textContent=status.reason+' / 検証済みバックアップ '+status.backups.length+'件';$('backupDialog').showModal();});

$('clearAbandoned').onclick=run(async()=>{await refreshReview();const uid=prompt('作業者に確認したうえで，破棄する未保存記録の利用者IDを指定してください．画面上の未保存変更は復元できません．\n'+reviewData.dirty_users.join('\n'));if(!uid)return;const reason=prompt('作業者への確認内容・破棄理由');if(!reason)return;await api(`/projects/${project.id}/media/${media.media_id}/clear-abandoned-edit`,{user_id:uid,reason});await refreshReview();});

// 画面構成：作業パネル・設定を機能別に分ける．保存/権限APIは既存経路を使う．
const settingsTabs = Array.from(document.querySelectorAll('[data-settings]'));

function settingsTab(id, focus = false) {
  for (const tab of settingsTabs) {
    const active = tab.dataset.settings === id;
    tab.setAttribute('aria-selected', String(active));
    $(tab.dataset.settings).hidden = !active;
    tab.tabIndex = active ? 0 : -1;
    if (active && focus) tab.focus();
  }
}

settingsTabs.forEach((tab, index) => {
  tab.addEventListener('click', () => settingsTab(tab.dataset.settings));
  tab.addEventListener('keydown', event => {
    const count = settingsTabs.length;
    const targets = {
      ArrowRight: (index + 1) % count,
      ArrowLeft: (index + count - 1) % count,
      Home: 0,
      End: count - 1,
    };
    if (!Object.hasOwn(targets, event.key)) return;
    event.preventDefault();
    event.stopPropagation();
    settingsTab(settingsTabs[targets[event.key]].dataset.settings, true);
  });
});
settingsTab('generalSettings');

function palette() {
  const select = $('classValue');
  const definitions = sets.find(set => set.id === setId)?.classes || [];
  const colors = new Map(definitions.map(item => [String(item.value), item.color]));
  const paletteElement = $('classPalette');
  paletteElement.replaceChildren();

  for (const option of select.options) {
    const value = Number(option.value);
    if (!Number.isInteger(value) || value < 1 || value > 65533) continue;
    const button = document.createElement('button');
    button.type = 'button';
    button.disabled = select.disabled;
    button.dataset.special = String(!colors.has(option.value));
    button.setAttribute('aria-pressed', String(option.value === select.value));

    const dot = document.createElement('span');
    dot.className = 'class-dot';
    dot.style.backgroundColor = colors.get(option.value) || '#99aabb';
    const label = document.createElement('span');
    label.className = 'class-label';
    label.textContent = option.text.replace(/^\d+\s+/, '');
    const code = document.createElement('span');
    code.className = 'class-code';
    code.textContent = 'ID ' + option.value;
    button.append(dot, label, code);
    button.addEventListener('click', () => {
      select.value = option.value;
      select.dispatchEvent(new Event('change'));
    });
    paletteElement.append(button);
  }
  $('classesEmpty').hidden = definitions.length > 0;
}
new MutationObserver(palette).observe($('classValue'),{childList:true,attributes:true,attributeFilter:['disabled']});$('classValue').addEventListener('change',palette);
function filterLibrary(){const text=$('mediaSearch').value.trim().toLowerCase(),state=$('mediaFilter').value;let count=0;for(const b of $('mediaList').children){b.hidden=!(b.dataset.name?.toLowerCase().includes(text)&&(state==='all'||state===b.dataset.state));if(!b.hidden)count++;}$('mediaCount').textContent=count+'件';$('mediaEmpty').hidden=count>0;$('mediaEmpty').textContent=$('mediaList').children.length?'条件に一致するデータがありません．':'まだデータがありません．画像・動画を登録してください．';}

function syncLibraryTools(){
 $('toggleMediaSearch').dataset.active=String(Boolean($('mediaSearch').value.trim()));
 $('toggleMediaFilter').dataset.active=String($('mediaFilter').value!=='all');
}

for(const [buttonId, fieldId] of [['toggleMediaSearch','mediaSearch'],['toggleMediaFilter','mediaFilter']]){
 const toggle=$(buttonId),field=$(fieldId);
 toggle.onclick=()=>{
  field.hidden=!field.hidden;
  toggle.setAttribute('aria-expanded',String(!field.hidden));
  if(!field.hidden)field.focus();
 };
}
$('mediaSearch').oninput=$('mediaFilter').onchange=()=>{filterLibrary();syncLibraryTools();};

const uploadFile=$('uploadFile'),addMedia=$('addMedia');
addMedia.onclick=()=>uploadFile.click();
uploadFile.onchange=run(async()=>{
 const file=uploadFile.files[0];
 uploadFile.value='';
 if(!file||addMedia.disabled||!uiRights.edit)return;
 const projectId=project.id;
 addMedia.disabled=true;
 addMedia.setAttribute('aria-busy','true');
 message('登録中…');
 try{
  const data=new FormData();
  data.append('file',file);
  await api(`/projects/${projectId}/media`,data);
  if(project?.id===projectId&&!$('workspace').hidden)await mediaList();
  message(file.name+' を追加しました．');
 }finally{
  addMedia.disabled=false;
  addMedia.removeAttribute('aria-busy');
 }
});
let uiRights={};
function workspaceUi(){const selected=!!media;$('reviewOpen').hidden=!selected;$('editLabels').hidden=!uiRights.manage;$('canvasEmpty').hidden=selected;$('imageControls').hidden=!selected;for(const row of $('mediaList').children)row.querySelector('.media-open').setAttribute('aria-current',String(row.dataset.media===media?.media_id));$('canvasMode').hidden=!oldView;$('canvasMode').textContent=oldView?'確認済みの旧版を参照中':'';for(const id of ['reviewOpen','previous','next','frame','timeline','fit','reviewFrame','reviewEmpty','approveMedia','reeditRequest','acceptReedit','reviewHistory','track','resolveUndecided','discardUnsaved','makeTargets','positiveTool','negativeTool','applyCandidate','clearAbandoned'])$(id).disabled=!selected||(['track','reviewFrame','reviewEmpty','resolveUndecided'].includes(id)&&!canEdit);}
const uiLoad=load;load=async function(m,n){try{return await uiLoad(m,n);}finally{workspaceUi();}};
const uiOpenProject=openProject;openProject=async function(p){$('mediaSearch').value='';$('mediaFilter').value='all';for(const id of ['toggleMediaSearch','toggleMediaFilter'])if($(id).getAttribute('aria-expanded')==='true')$(id).click();syncLibraryTools();await uiOpenProject(p);workspaceUi();};
const uiShow=show;show=function(id){uiShow(id);document.body.dataset.view=id;$('accountMenu').hidden=!user;$('accountMenu').open=false;if(id!=='workspace'){$('exportOpen').hidden=true;$('reviewOpen').hidden=true;}};
new MutationObserver(()=>{const count=$('projectRows').children.length;$('projectCount').textContent=count+'プロジェクト';$('projectsEmpty').hidden=count>0;}).observe($('projectRows'),{childList:true});
const settingsOpen=$('settingsBtn').onclick;$('settingsBtn').onclick=run(async()=>{await settingsOpen();if(!$('settingsDialog').open)return;settingsTab('generalSettings');for(const row of $('classRows').children){row.children[0].setAttribute('aria-label','クラス番号');row.children[1].setAttribute('aria-label','クラス名');row.children[2].setAttribute('aria-label','クラス色');}if(user.system_admin){const rows=await api('/users');$('memberUserPicker').replaceChildren(new Option('利用者IDを直接入力',''));for(const u of rows.filter(u=>u.active))$('memberUserPicker').add(new Option(`${u.display_name}${u.username?'（'+u.username+'）':''}`,u.id));const names=new Map(rows.map(u=>[u.id,u.display_name]));const members=await api(`/projects/${project.id}/members`);$('memberList').replaceChildren();for(const m of members){const row=document.createElement('div');row.textContent=`${names.get(m.user_id)||m.user_id} · ${{manager:'管理者',editor:'編集者',viewer:'閲覧専用'}[m.role]}`;$('memberList').append(row);}}});
async function labelsSettings(){if(!await flush())return;if(!uiRights.labels)throw Error('ラベル設定にはプロジェクト管理権限が必要です．');$('classRows').replaceChildren();for(const c of sets.find(s=>s.id===setId)?.classes||[])classRow(c);$('labelsDialog').showModal();}
$('editLabels').onclick=run(labelsSettings);$('memberUserPicker').onchange=()=>{$('memberId').value=$('memberUserPicker').value;};

$('size').addEventListener('input',()=>{$('brushValue').textContent=$('size').value+' px';});
let noticeTimeout;const uiMessage=message;message=function(text){clearTimeout(noticeTimeout);$('message').classList.remove('is-muted');uiMessage(text);noticeTimeout=setTimeout(()=>{$('message').classList.add('is-muted');},8000);};
// Menus close after an action and when clicking outside, leaving the Canvas clear.
document.addEventListener('click',e=>{if(!$('accountMenu').contains(e.target))$('accountMenu').open=false;});for(const b of $('accountMenu').querySelectorAll('button'))b.addEventListener('click',()=>{$('accountMenu').open=false;});
workspaceUi();
function reviewControls(){if(!media||!reviewData)return;const approved=reviewData.state==='approved',locked=reviewData.locked;$('reeditRequest').hidden=!approved||!canEdit;$('acceptReedit').hidden=!approved||!uiRights.manage||!reviewData.requests.some(r=>r.status==='pending');$('approveMedia').hidden=locked||!uiRights.review;$('approveMedia').disabled=!reviewData.targets.length||reviewData.confirmed<reviewData.targets.length;$('approveMedia').title=$('approveMedia').disabled?'すべての対象フレームを確認すると承認できます．':'';for(const id of ['classValue','size'])$(id).disabled=!canEdit||locked;for(const id of ['reviewFrame','reviewEmpty','resolveUndecided'])$(id).disabled=!canEdit||locked;if(!canEdit)activeTool='pan';$('canvasMode').hidden=!locked&&!oldView;if(locked&&!oldView)$('canvasMode').textContent='編集ロック中';}
const reviewUiBase=refreshReview;refreshReview=async function(){await reviewUiBase();reviewControls();samControls();};const workspaceUiBase=workspaceUi;workspaceUi=function(){workspaceUiBase();reviewControls();samControls();};

$('reviewOpen').onclick=run(async()=>{if(!media)return;await refreshReview();$('reviewPanel').showModal();});

async function samStatus(){if(!project)return;const status=await api(`/projects/${project.id}/ai-status`);if(!status.ready||status.research_busy)message(status.reason||'SAMを利用できません．');}
const samProjectBase=openProject;openProject=async function(p){await samProjectBase(p);await samStatus();};

const samLoadBase=load;load=async function(m,n,recover=false){
 if(samApplying||loading)return;
 const sameMedia=media?.media_id===m.media_id,previousEnd=$('trackEnd').value;
 if(!loading){if(!await flush())return;samReset({keepSeed:sameMedia&&!recover});}
 try{return await samLoadBase(m,n);}finally{if(sameMedia&&previousEnd!=='')$('trackEnd').value=previousEnd;if(media?.media_id===m.media_id&&index===n&&(!sameMedia||recover))samRecoveryPending=true;samControls();}
};
const samOpenBase=openProject;openProject=async function(p){if(!await flush())return;samReset();await samOpenBase(p);samControls();};
for(const id of ['classValue','classSet'])$(id).addEventListener('change',()=>{samReset();});
const samChangedBase=changed;changed=function(){if(samPreview||samSeed)samReset({keepSeed:samSeedHere()&&samSeed.index!==index});samChangedBase();samControls();};
samControls();

for(const [id, tool] of [
 ['brushTool','brush'], ['eraserTool','erase'], ['panTool','pan'],
 ['positiveTool','positive'], ['negativeTool','negative'],
]){
 $(id).onclick=()=>{activeTool=tool;samControls();};
}
$('clearMask').onclick=run(async()=>{
 const target=samKey(),painted=classes;
 if($('clearMask').disabled||!samEditable())return;
 // Clearing a SAM draft alone must not create an empty annotation or dirty record.
 if(!classes.some(v=>v!==0)){samReset();message('SAMの指定点と未確定の輪郭をクリアしました．');return;}
 if(!await markEditing())return;
 if(target!==samKey()||painted!==classes||!samEditable()||samApplying||loading||samTracking)return;
 history.push([classes.slice(),owners.slice()]);if(history.length>20)history.shift();future=[];
 samReset({keepSeed:samSeedHere()&&samSeed.index!==index});classes.fill(0);owners.fill(0);changed();samControls();message('現在フレームをクリアしました．');
});

// Drag the boundary itself, without starting an annotation stroke.
const PANEL_WIDTH_KEY='annotation-platform:panel-widths:v1';
function panelLimits(side){
 const total=$('panels').clientWidth,other=side==='left'?'right':'left',minimum=side==='left'?150:210;
 const remaining=$(other).hidden?0:$(other).getBoundingClientRect().width;
 const handles=$('leftRail').offsetWidth+$('rightRail').offsetWidth;
 return {minimum,maximum:Math.max(minimum,total-remaining-handles-360)};
}
function panelWidth(side,width){
 if($('panels').clientWidth<651)return;
 const {minimum,maximum}=panelLimits(side);$(side).style.width=Math.round(Math.max(minimum,Math.min(maximum,width)))+'px';
 $(side+'Resize').setAttribute('aria-valuemin',String(minimum));$(side+'Resize').setAttribute('aria-valuemax',String(Math.round(maximum)));$(side+'Resize').setAttribute('aria-valuenow',String(Math.round($(side).getBoundingClientRect().width)));
}
function savePanelWidths(){try{localStorage.setItem(PANEL_WIDTH_KEY,JSON.stringify(Object.fromEntries(['left','right'].map(side=>[side,parseFloat($(side).style.width)||$(side).getBoundingClientRect().width]))));}catch{}}
function syncSplitters(){
 for(const side of ['left','right']){
  const collapsed=$(side).hidden;
  const label=side==='left'?'データ一覧':'アノテーションパネル';
  const toggle=$(side+'Toggle');
  $(side+'Resize').hidden=collapsed;
  $(side+'Rail').classList.toggle('is-collapsed',collapsed);
  toggle.textContent=(side==='left')===collapsed?'›':'‹';
  toggle.setAttribute('aria-expanded',String(!collapsed));
  toggle.title=label+(collapsed?'を開く':'をたたむ');
  toggle.setAttribute('aria-label',toggle.title);
 }
}
try{const widths=JSON.parse(localStorage.getItem(PANEL_WIDTH_KEY)||'{}');for(const side of ['left','right'])if(Number.isFinite(widths[side])&&widths[side]>=100&&widths[side]<10000)$(side).style.width=widths[side]+'px';}catch{}
for(const side of ['left','right']){
 const handle=$(side+'Resize');let drag=null;
 handle.onpointerdown=e=>{if(e.button!==0)return;e.preventDefault();drag={x:e.clientX,width:$(side).getBoundingClientRect().width};handle.setPointerCapture(e.pointerId);handle.classList.add('is-dragging');document.body.classList.add('resizing-panels');};
 handle.onpointermove=e=>{if(!drag)return;panelWidth(side,drag.width+(e.clientX-drag.x)*(side==='left'?1:-1));};
 const finish=()=>{if(!drag)return;drag=null;handle.classList.remove('is-dragging');document.body.classList.remove('resizing-panels');savePanelWidths();fit();};
 handle.onpointerup=finish;handle.onpointercancel=finish;handle.onlostpointercapture=finish;
 handle.ondblclick=()=>{$(side).style.width='';savePanelWidths();fit();};
 handle.onkeydown=e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;e.preventDefault();e.stopPropagation();const {minimum,maximum}=panelLimits(side),delta=(e.key==='ArrowRight'?1:-1)*(side==='left'?1:-1)*12;panelWidth(side,e.key==='Home'?minimum:e.key==='End'?maximum:$(side).getBoundingClientRect().width+delta);savePanelWidths();fit();};
 $(side+'Toggle').onclick=()=>{
  $(side).hidden=!$(side).hidden;
  syncSplitters();
  for(const visibleSide of ['left','right']){
   if(!$(visibleSide).hidden && $(visibleSide).style.width)panelWidth(visibleSide,$(visibleSide).getBoundingClientRect().width);
  }
  fit();
 };
}
syncSplitters();new ResizeObserver(()=>{if($('workspace').hidden||$('panels').clientWidth<651)return;for(const side of ['left','right'])if(!$(side).hidden&&$(side).style.width)panelWidth(side,$(side).getBoundingClientRect().width);fit();}).observe($('panels'));
