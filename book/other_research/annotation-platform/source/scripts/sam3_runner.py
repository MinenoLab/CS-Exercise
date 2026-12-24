"""1ジョブだけGPUを使い，終了時にプロセスごと解放するSAM3ランナー．"""
import argparse,ctypes,os,signal,sys,json,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'services/vendor/sam3'))
p=argparse.ArgumentParser();p.add_argument('--request',type=Path,required=True);args=p.parse_args();request=json.loads(args.request.read_text());folder=args.request.parent
# Service death also terminates the GPU child. No other research process is signalled.
ctypes.CDLL(None).prctl(1,signal.SIGTERM)
if os.getppid()==1:raise SystemExit('Parent already exited')
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
from PIL import Image
import torch
from sam3.model.sam3_video_predictor import Sam3VideoPredictor

def status(state,**kw):
 path=folder/'status.json';temp=folder/'status.tmp';temp.write_text(json.dumps(dict(state=state,**kw)));temp.replace(path)
started=time.perf_counter();done=[];session=None
try:
 status('loading',progress=0,frames=[])
 torch.cuda.set_device(0)
 predictor=Sam3VideoPredictor(checkpoint_path=request['checkpoint'],bpe_path=request['bpe'],compile=False)
 session=predictor.handle_request(dict(type='start_session',resource_path=str(folder/'frames'),offload_video_to_cpu=True,offload_state_to_cpu=True))['session_id']
 def emit(result):
  outputs=result['outputs'];ids=np.asarray(outputs['out_obj_ids']);masks=np.asarray(outputs['out_binary_masks']);selected=np.where(ids==request['object_id'])[0]
  mask=np.zeros((request['height'],request['width']),dtype=np.uint8)
  if len(selected):mask=np.asarray(masks[selected[0]],dtype=np.uint8)*255
  if mask.shape!=(request['height'],request['width']):raise ValueError('SAM output dimensions mismatch')
  index=int(result['frame_index']);dest=folder/'masks'/f'{index}.png';temp=dest.with_suffix('.tmp.png');Image.fromarray(mask).save(temp);temp.replace(dest)
  if index not in done:done.append(index)
  status('running',progress=len(done)/request['count'],frames=sorted(done))
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  points=request['points'];emit(predictor.handle_request(dict(type='add_prompt',session_id=session,frame_index=0,obj_id=request['object_id'],points=[[x/request['width'],y/request['height']] for x,y,l in points],point_labels=[l for x,y,l in points])))
  if request['count']>1:
   for result in predictor.handle_stream_request(dict(type='propagate_in_video',session_id=session,propagation_direction='forward',start_frame_index=0,max_frame_num_to_track=request['count']-1)):emit(result)
 if len(done)!=request['count']:raise ValueError('SAM output frame count mismatch')
 status('completed',progress=1,frames=sorted(done),seconds=time.perf_counter()-started,max_gpu_mb=torch.cuda.max_memory_allocated()/1024**2)
except BaseException as exc:
 import traceback
 traceback.print_exc();status('failed',error=str(exc),frames=sorted(done),seconds=time.perf_counter()-started);raise
finally:
 if session:
  try:predictor.handle_request(dict(type='close_session',session_id=session))
  except Exception:pass
