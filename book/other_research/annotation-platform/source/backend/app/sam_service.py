"""専用8002のSAMサービス．モデルは専用常駐子プロセスだけで保持．"""
import base64,hmac,io,json,os,secrets,shutil,subprocess,threading,uuid
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI,Request,HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from .settings import Settings
from .media import inside
from .sam_runtime import ResidentSamRuntime

def gpu_status(ignore_pids=()):
 try:
  result=subprocess.run(['nvidia-smi','--id=0','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
  other=[]
  for line in result.stdout.splitlines():
   pid,name=line.split(',',1);name=name.strip()
   if int(pid.strip()) in ignore_pids:continue
   if not any(name.endswith(s) for s in ('gnome-remote-desktop-daemon','Xorg','gnome-shell')):other.append(dict(pid=int(pid.strip()),name=name))
  free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=5).strip())
  return dict(research_busy=bool(other),free_mb=free,reason='他のGPU計算が動作中です．' if other else '')
 except Exception:return dict(research_busy=True,free_mb=0,reason='GPUの使用状況を確認できません．')

def create_sam_service(config,runtime_factory=ResidentSamRuntime,gpu_probe=gpu_status,gpu_options=None):
 s=Settings.load(Path(config));root=inside(s.data_dir,'staging','sam-service');root.mkdir(parents=True,exist_ok=True,mode=0o700);models=inside(s.data_dir,'models','sam3');models.mkdir(parents=True,exist_ok=True,mode=0o700);secret=models/'service.token'
 if not secret.exists():
  fd=os.open(secret,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
  with os.fdopen(fd,'w') as f:f.write(secrets.token_urlsafe(48))
 token=secret.read_text().strip();runtime=runtime_factory(s,root,models);stop=threading.Event()
 def janitor():
  while not stop.wait(2):runtime.monitor(gpu_probe)
 @asynccontextmanager
 async def lifespan(app):
  thread=threading.Thread(target=janitor,daemon=True);thread.start()
  try:yield
  finally:stop.set();thread.join(6);runtime.stop('SAMサービスが終了しました．',pause=False)
 app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan);app.state.sam_runtime=runtime
 def auth(request):
  if not hmac.compare_digest(request.headers.get('authorization',''),'Bearer '+token):raise HTTPException(401,'認証が必要です．')
 @app.get('/health')
 def health():
  info=runtime.info();status=gpu_probe([info['runtime_pid']] if info['runtime_pid'] else [])
  if info['paused']:status['reason']='管理者がSAMを手動停止しています．'
  return dict(ready=not info['paused'],**info,**status)
 @app.post('/runtime/stop')
 def pause(request:Request):auth(request);runtime.stop();return {'paused':True,'model_loaded':False}
 @app.post('/runtime/resume')
 def resume(request:Request):auth(request);runtime.resume();return {'paused':False}
 @app.post('/jobs')
 async def submit(request:Request):
  auth(request)
  from starlette.concurrency import run_in_threadpool
  body=await request.body()
  if len(body)>256*1024*1024:raise HTTPException(413,'入力画像が大きすぎます．')
  try:data=json.loads(body)
  except (ValueError,TypeError):raise HTTPException(400,'JSON入力が不正です．')
  if not isinstance(data,dict):raise HTTPException(400,'JSONオブジェクトが必要です．')
  return await run_in_threadpool(start,data)
 def start(data):
  import tomllib
  options=gpu_options if gpu_options is not None else tomllib.loads((s.code_dir/'config/ai.toml').read_text())
  if not options['gpu_enabled'] or not options['allocation']:raise HTTPException(503,'GPU利用が許可されていません．')
  frames=data.get('frames');points=data.get('points');obj=data.get('object_id')
  if not isinstance(frames,list) or not 1<=len(frames)<=96 or not isinstance(points,list) or not 1<=len(points)<=100 or type(obj) is not int or obj<=0:raise HTTPException(400,'推論入力が不正です．')
  with runtime.lock:
   info=runtime.info()
   if info['paused']:raise HTTPException(503,'SAMは管理者が手動停止しています．')
   if info['active']:raise HTTPException(409,'SAM推論が実行中です．')
   status=gpu_probe([info['runtime_pid']] if info['runtime_pid'] else [])
   if status['research_busy'] or status['free_mb']<16000:raise HTTPException(409,status['reason'] or 'GPUの空きメモリが不足しています．')
   jid=uuid.uuid4().hex;folder=root/jid;folder.mkdir();(folder/'frames').mkdir();(folder/'masks').mkdir()
   try:
    dimensions=None
    for n,encoded in enumerate(frames):
     raw=base64.b64decode(encoded,validate=True)
     with Image.open(io.BytesIO(raw)) as im:
      if not dimensions:dimensions=im.size
      if im.size!=dimensions or im.width*im.height>32000000:raise ValueError('フレーム寸法が不正です．')
      im.convert('RGB').save(folder/'frames'/f'{n:05d}.jpg',quality=95)
    w,h=dimensions
    for point in points:
     if not isinstance(point,list) or len(point)!=3:raise ValueError('指定点が不正です．')
     x,y,label=point
     if type(x) not in (int,float) or type(y) not in (int,float) or not 0<=x<w or not 0<=y<h or type(label) is not int or label not in (0,1):raise ValueError('指定点が不正です．')
    if not any(p[2] for p in points):raise ValueError('対象の点が必要です．')
    (folder/'request.json').write_text(json.dumps(dict(width=w,height=h,count=len(frames),points=points,object_id=obj)))
    runtime.submit(jid,folder,len(frames));return {'id':jid}
   except Exception as exc:
    if jid not in runtime.jobs:shutil.rmtree(folder)
    raise HTTPException(409 if isinstance(exc,RuntimeError) else 400,str(exc))
 def get(jid):
  try:return runtime.get(jid)
  except KeyError:raise HTTPException(404,'ジョブがありません．')
 @app.get('/jobs/{jid}')
 def status(jid:str,request:Request):
  auth(request);job,state=get(jid)
  if state['state']=='failed':
   log=root/'runtime.log';state['log_tail']=log.read_text(errors='replace')[-4000:] if log.exists() else ''
  return state
 @app.get('/jobs/{jid}/frames/{n}')
 def mask(jid:str,n:int,request:Request):
  auth(request);job,state=get(jid);path=job['folder']/'masks'/f'{n}.png'
  if not path.is_file():raise HTTPException(404,'候補がありません．')
  return FileResponse(path,media_type='image/png')
 @app.delete('/jobs/{jid}')
 def cleanup(jid:str,request:Request):auth(request);get(jid);runtime.cleanup(jid);return {'ok':True}
 return app
