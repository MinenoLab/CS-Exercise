export function setupVideoEditor({api,onSaved}){
 const $=id=>document.getElementById(id);
 const dialog=$('videoDialog'),video=$('editPlayer'),still=$('editStill'),seek=$('editSeek');
 let source,clips=[],selected,cursor=0,undo=[],times=[],boundaries=[];
 let playback=null,animation=0,committing=false;
 const origins=new Map();
 let transcriptTimer=0,seekCue=null,scrubbing=null;
 const filmstrip=$('editThumbnails');

 const showTime=seconds=>{
  const whole=Math.floor(seconds);
  return `${Math.floor(whole/60)}:${String(whole%60).padStart(2,'0')}.${Math.floor((seconds-whole)*10+1e-6)}`;
 };
 const clipAt=frame=>clips.find(clip=>clip.start<=frame&&frame<clip.end);
 const frameUrl=frame=>`/api/projects/${source.projectId}/media/${source.media.media_id}/frames/${frame}/image`;

 function drawPosition(){
  const count=source.media.frame_count;
  const time=seekCue?.timeline??times[cursor];
  seek.value=time;
  const percent=time/times[count]*100;
  $('editFilmstripPlayhead').style.left=`${percent}%`;
  const position=showTime(time);
  filmstrip.setAttribute('aria-valuenow',String(time));
  filmstrip.setAttribute('aria-valuetext',position);
  seek.setAttribute('aria-valuetext',position);
  $('editTime').textContent=`${position} / ${showTime(times[count])}`;
  $('editBack').disabled=cursor===0;
  $('editForward').disabled=cursor===count-1;
  const clip=clipAt(cursor);
  $('editSplit').disabled=committing||!clip||clip.start===cursor||clips.length>=100;
  $('editDelete').disabled=committing||!selected||clips.length<2;
  $('editUndo').disabled=committing||!undo.length;

 }

 function drawClips(){
  const track=$('editClips');track.replaceChildren();
  const total=times.at(-1);
  for(const clip of clips){
   const segment=document.createElement('span');
   segment.className='video-clip';
   segment.classList.toggle('is-selected',clip===selected);
   segment.style.left=`${times[clip.start]/total*100}%`;
   segment.style.width=`${(times[clip.end]-times[clip.start])/total*100}%`;
   track.append(segment);
  }
  const duration=clips.reduce((total,clip)=>total+times[clip.end]-times[clip.start],0);
  $('editDuration').textContent=`残す長さ ${showTime(duration)}`;
  $('commitEdit').disabled=committing||!clips.length;
  drawPosition();
 }

 function showFrame(){
  const url=frameUrl(cursor);
  if(still.getAttribute('src')!==url)still.src=url;
 }

 function setPosition(frame,cue=null,preview=true){
  seekCue=cue;
  cursor=Math.max(0,Math.min(source.media.frame_count-1,frame));
  selected=clipAt(cursor);
  if(preview)showFrame();
  drawClips();
 }

 function pause(){
  playback=null;cancelAnimationFrame(animation);video.pause();
  video.hidden=true;still.hidden=false;$('editPlay').textContent='再生';
  if(source)showFrame();
 }

 function takeSnapshot(){undo.push({clips,selected,cursor});}

 function split(){
  if($('editSplit').disabled)return;
  pause();takeSnapshot();
  const clip=clipAt(cursor);
  const right={start:cursor,end:clip.end};
  clips=clips.flatMap(item=>item===clip?[{start:clip.start,end:cursor},right]:[item]);
  selected=right;drawClips();
 }

 function removeClip(){
  if($('editDelete').disabled)return;
  pause();takeSnapshot();
  const removed=selected;
  clips=clips.filter(clip=>clip!==removed);
  const next=clips.find(clip=>clip.start>=removed.end)||clips.at(-1);
  setPosition(next.start);
 }

 function undoEdit(){
  if(!undo.length||committing)return;
  pause();seekCue=null;({clips,selected,cursor}=undo.pop());showFrame();drawClips();
 }

 function advance(end){
  seekCue=null;
  const next=clips.find(clip=>clip.end>end);
  if(!next){pause();drawPosition();return;}
  cursor=Math.max(next.start,end);drawPosition();
  if(playback.fallback){showFrame();scheduleFallback();}
  else beginRun(playback);
 }

 function scheduleFallback(){
  const current=playback;
  const clip=clipAt(cursor);
  const started=performance.now(),from=cursor;
  function tick(now){
   if(playback!==current)return;
   if(now-started<85){animation=requestAnimationFrame(tick);return;}
   const position=(seekCue?.timeline??times[from])+(now-started)/1000;
   seekCue=null;
   if(position>=times[clip.end]){
    cursor=clip.end-1;drawPosition();advance(clip.end);return;
   }
   while(cursor+1<clip.end&&times[cursor+1]<=position)cursor++;
   showFrame();drawPosition();scheduleFallback();
  }
  animation=requestAnimationFrame(tick);
 }

 async function beginRun(current){
  const {media,mapping,projectId}=source;
  const row=mapping[cursor],original=row.source_media;
  const clip=clipAt(cursor),end=Math.min(clip.end,boundaries[cursor]);
  const location=frame=>{
   const entry=mapping[frame];
   return Math.max(0,entry.pts==null?entry.source_index/media.fps:entry.pts-origins.get(original));
  };
  try{
   if(!origins.has(original)){
    const first=original===media.media_id?mapping[0]:(await api(`/projects/${projectId}/media/${original}/mapping`))[0];
    if(playback!==current)return;
    origins.set(original,first?.pts??0);
   }
   const url=`/api/projects/${projectId}/media/${original}/preview-video`;
   if(video.getAttribute('src')!==url)video.src=url;
   const last=end-1;
   const duration=end<boundaries[cursor]?location(end)-location(last):1/media.fps;
   const stopAt=location(last)+Math.max(.001,duration);
   video.currentTime=seekCue?.original??(location(cursor)+(seekCue?.offset??0));
   await video.play();
   if(playback!==current)return;
   video.hidden=false;still.hidden=true;
   function tick(){
    if(playback!==current)return;
    if(!video.seeking)seekCue=null;
    if(!video.seeking&&(video.ended||video.currentTime>=stopAt)){cursor=last;advance(end);return;}
    while(cursor<last&&location(cursor+1)<=video.currentTime)cursor++;
    drawPosition();animation=requestAnimationFrame(tick);
   }
   animation=requestAnimationFrame(tick);
  }catch{
   if(playback!==current)return;
   video.pause();video.hidden=true;still.hidden=false;
   current.fallback=true;
   $('editNotice').textContent='この形式は画像でプレビューします．';
   showFrame();scheduleFallback();
  }
 }

 function togglePlayback(){
  if(playback){pause();return;}
  if(!clipAt(cursor))setPosition((clips.find(clip=>clip.start>cursor)||clips[0]).start);
  else if(cursor===clips.at(-1).end-1&&!seekCue)setPosition(clips[0].start);
  $('editPlay').textContent='一時停止';playback={fallback:false};beginRun(playback);
 }

 function firstAtOrAfter(values, target){
  let low=0,high=values.length;
  while(low<high){
   const middle=Math.floor((low+high)/2);
   if(values[middle]<target)low=middle+1;
   else high=middle;
  }
  return low;
 }

 function frameForTime(seconds){
  const next=firstAtOrAfter(times,seconds);
  return times[next]===seconds?next:Math.max(0,next-1);
 }

 function seekToTime(seconds,preview=true){
  const timeline=Math.max(0,Math.min(times.at(-1)-0.000001,seconds));
  const frame=frameForTime(timeline);
  setPosition(frame,{timeline,offset:timeline-times[frame]},preview);
 }

 function seekFromFilmstrip(clientX,preview){
  const bounds=filmstrip.getBoundingClientRect();
  seekToTime((clientX-bounds.left)/bounds.width*times.at(-1),preview);
 }

 function buildThumbnails(){
  const total=times.at(-1),size=Math.min(source.media.frame_count,12);
  const images=Array.from({length:size},(_,i)=>{
   const frame=frameForTime(total*(i+0.5)/size);
   const image=document.createElement('img');image.alt='';image.decoding='async';image.draggable=false;
   image.src=`/api/projects/${source.projectId}/media/${source.media.media_id}/frames/${frame}/edit-thumbnail`;
   return image;
  });
  $('editFilmstrip').replaceChildren(...images);
 }

 filmstrip.onpointerdown=e=>{
  if(!source||committing||e.button!==0||scrubbing!==null)return;
  filmstrip.focus({preventScroll:true});pause();
  scrubbing=e.pointerId;filmstrip.setPointerCapture(e.pointerId);seekFromFilmstrip(e.clientX,true);
 };
 filmstrip.onpointermove=e=>{if(scrubbing===e.pointerId)seekFromFilmstrip(e.clientX,false);};
 filmstrip.onpointerup=e=>{
  if(scrubbing!==e.pointerId)return;
  scrubbing=null;seekFromFilmstrip(e.clientX,true);
 };
 filmstrip.onlostpointercapture=e=>{
  if(scrubbing!==e.pointerId)return;
  scrubbing=null;if(source)showFrame();
 };
 filmstrip.onkeydown=e=>{
  if(!source||committing)return;
  const delta={ArrowLeft:-0.1,ArrowRight:0.1,ArrowDown:-0.1,ArrowUp:0.1};
  if(!(e.key in delta)&&!['Home','End'].includes(e.key))return;
  e.preventDefault();pause();
  const time=seekCue?.timeline??times[cursor];
  seekToTime(e.key==='Home'?0:e.key==='End'?times.at(-1):time+delta[e.key]);
 };

 function drawTranscript(segments, base){
  const available=source.mapping.map(row=>Math.max(0,row.pts==null?row.source_index/source.media.fps:row.pts-base));
  const rows=[];
  for(const segment of segments){
   let frame=firstAtOrAfter(available,segment.start);
   if(frame>0&&available[frame]!==segment.start){
    const previous=frame-1;
    const end=frame<boundaries[previous]?available[frame]:available[previous]+1/source.media.fps;
    if(segment.start<end)frame=previous;
   }
   if(available[frame]===undefined||available[frame]>=segment.end)continue;
   const original=Math.max(available[frame],segment.start);
   const cue={original,timeline:times[frame]+original-available[frame]};
   const line=document.createElement('button');line.type='button';line.className='transcript-line';
   const time=document.createElement('span');time.className='transcript-time';time.textContent=showTime(segment.start);
   const words=document.createElement('span');words.textContent=segment.text;
   line.append(time,words);
   line.onclick=()=>{pause();setPosition(frame,cue);};
   rows.push(line);
  }
  $('editTranscriptLines').replaceChildren(...rows);
  $('editTranscriptStatus').textContent=rows.length?'':'この動画で表示できる発話はありません．';
 }

 async function refreshTranscript(start=false){
  const opened=source;
  if(!opened||!dialog.open)return;
  const {projectId,media,mapping}=opened,original=mapping[0].source_media;
  const resource=`/projects/${projectId}/media/${original}/transcript`;
  const status=$('editTranscriptStatus'),button=$('editTranscriptStart');
  clearTimeout(transcriptTimer);button.hidden=true;
  try{
   const result=await api(resource,start?{}:undefined);
   if(source!==opened||!dialog.open)return;
   if(['idle','running','busy'].includes(result.state)){
    status.textContent=result.state==='running'?'文字起こし中…':'文字起こしを準備しています…';
    transcriptTimer=setTimeout(()=>refreshTranscript(),1800);
    return;
   }
   if(result.state==='ready'){
    const first=original===media.media_id?mapping[0]:(await api(`/projects/${projectId}/media/${original}/mapping`))[0];
    if(source===opened&&dialog.open)drawTranscript(result.segments,first?.pts??0);
    return;
   }
   const labels={no_audio:'この動画には音声がありません．',
    unavailable:'文字起こしモデルを利用できません．',error:result.message};
   status.textContent=labels[result.state]??'文字起こしを利用できません．';
   button.hidden=result.state!=='error';
  }catch{
   if(source!==opened||!dialog.open)return;
   status.textContent='文字起こしの状態を取得できませんでした．';button.hidden=false;
  }
 }

 $('editTranscriptStart').onclick=()=>refreshTranscript(true);

 function open(data){
  source=data;origins.clear();undo=[];
  const count=data.media.frame_count,fps=data.media.fps;
  const first=data.mapping[0]?.timeline_time??0;
  times=[0];boundaries=new Array(count);
  for(let n=1;n<count;n++){
   const time=(data.mapping[n]?.timeline_time??first+n/fps)-first;
   times.push(time>times[n-1]?time:times[n-1]+1/fps);
  }
  times.push(times[count-1]+1/fps);
  for(let n=count-1;n>=0;n--){
   const current=data.mapping[n],next=data.mapping[n+1];
   boundaries[n]=next?.source_media===current.source_media&&next.source_index===current.source_index+1&&next.segment===current.segment?boundaries[n+1]:n+1;
  }
  clips=[{start:0,end:count}];seek.max=times.at(-1);filmstrip.setAttribute('aria-valuemax',seek.max);
  $('editTicks').replaceChildren(...Array.from({length:5},(_,i)=>{
   const tick=document.createElement('span');tick.textContent=showTime(times[count]*i/4);return tick;
  }));
  $('videoSourceName').textContent=data.media.name;
  $('editVideoName').value=(data.media.name+' 編集版').slice(0,255);
  $('editNotice').textContent='';
  $('editTranscriptStatus').textContent='';$('editTranscriptLines').replaceChildren();
  buildThumbnails();setPosition(data.frame);dialog.showModal();refreshTranscript();
 }

 seek.oninput=()=>{pause();seekToTime(Number(seek.value));};
 $('editBack').onclick=()=>{pause();setPosition(cursor-1);};
 $('editForward').onclick=()=>{pause();setPosition(cursor+1);};
 $('editPlay').onclick=togglePlayback;
 $('editSplit').onclick=split;$('editDelete').onclick=removeClip;$('editUndo').onclick=undoEdit;
 dialog.addEventListener('keydown',e=>{
  if(e.key.toLowerCase()==='z'&&(e.ctrlKey||e.metaKey)&&!e.shiftKey&&e.target.id!=='editVideoName'){
   e.preventDefault();undoEdit();
  }
 });
 dialog.addEventListener('cancel',e=>{if(committing)e.preventDefault();});
 dialog.addEventListener('close',()=>{
  clearTimeout(transcriptTimer);pause();video.removeAttribute('src');video.load();still.removeAttribute('src');$('editFilmstrip').replaceChildren();scrubbing=null;source=null;
 });
 $('videoEditForm').onsubmit=async e=>{
  e.preventDefault();if(committing)return;
  const name=$('editVideoName').value.trim();
  if(!name){$('editNotice').textContent='編集版の名前を入力してください．';return;}
  pause();committing=true;dialog.querySelector('.closeDialog').disabled=true;drawClips();
  try{
   const ranges=clips.map(({start,end})=>[start,end-1]);
   await api(`/projects/${source.projectId}/media/${source.media.media_id}/edits`,{ranges,name});
   dialog.close();await onSaved();
  }catch(error){$('editNotice').textContent=error.message;}
  finally{committing=false;dialog.querySelector('.closeDialog').disabled=false;if(source)drawClips();}
 };
 return {open};
}
