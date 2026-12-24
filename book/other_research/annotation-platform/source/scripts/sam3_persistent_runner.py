"""最初の要求でSAM3をロードし，停止されるまで重みを再利用する．"""
import argparse,json,os,sys,threading,time,traceback
from pathlib import Path

def atomic(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data));temp.replace(path)

class SamEngine:
    def __init__(self,root,checkpoint,bpe):
        self.root,self.checkpoint,self.bpe=Path(root),checkpoint,bpe;self.predictor=None;self.loads=0

    def run(self,folder):
        started=time.perf_counter();request=json.loads((folder/'request.json').read_text());done=[];session=None;load_seconds=0;session_seconds=0;infer_seconds=0;cleanup_seconds=0;error=None;reused=self.predictor is not None
        def status(state,**kw):atomic(folder/'status.json',dict(state=state,frames=sorted(done),progress=len(done)/request['count'],**kw))
        def cancelled():
            if (folder/'cancel').exists():raise RuntimeError('SAM推論を中止しました．')
        try:
            status('loading');cancelled()
            if self.predictor is None:
                tick=time.perf_counter()
                import torch
                from sam3.model.sam3_video_predictor import Sam3VideoPredictor
                self.torch=torch;torch.cuda.set_device(0)
                self.predictor=Sam3VideoPredictor(checkpoint_path=self.checkpoint,bpe_path=self.bpe,compile=False)
                torch.cuda.synchronize();load_seconds=time.perf_counter()-tick;self.loads+=1
                atomic(self.root/'runtime.json',dict(state='ready',pid=os.getpid(),model_load_count=self.loads))
            import numpy as np
            from PIL import Image
            torch=self.torch;cancelled();torch.cuda.reset_peak_memory_stats()
            tick=time.perf_counter()
            session=self.predictor.handle_request(dict(type='start_session',resource_path=str(folder/'frames'),offload_video_to_cpu=True,offload_state_to_cpu=True))['session_id']
            torch.cuda.synchronize();session_seconds=time.perf_counter()-tick
            def emit(result):
                cancelled();outputs=result['outputs'];ids=np.asarray(outputs['out_obj_ids']);masks=np.asarray(outputs['out_binary_masks']);selected=np.where(ids==request['object_id'])[0]
                mask=np.zeros((request['height'],request['width']),dtype=np.uint8)
                if len(selected):mask=np.asarray(masks[selected[0]],dtype=np.uint8)*255
                if mask.shape!=(request['height'],request['width']):raise ValueError('SAM output dimensions mismatch')
                index=int(result['frame_index']);dest=folder/'masks'/f'{index}.png';temp=dest.with_suffix('.tmp.png');Image.fromarray(mask).save(temp);temp.replace(dest)
                if index not in done:done.append(index)
                status('running')
            tick=time.perf_counter()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                cancelled();points=request['points'];emit(self.predictor.handle_request(dict(type='add_prompt',session_id=session,frame_index=0,obj_id=request['object_id'],points=[[x/request['width'],y/request['height']] for x,y,l in points],point_labels=[l for x,y,l in points])))
                if request['count']>1:
                    for result in self.predictor.handle_stream_request(dict(type='propagate_in_video',session_id=session,propagation_direction='forward',start_frame_index=0,max_frame_num_to_track=request['count']-1)):emit(result)
                torch.cuda.synchronize()
            infer_seconds=time.perf_counter()-tick
            if len(done)!=request['count']:raise ValueError('SAM output frame count mismatch')
        except BaseException as exc:
            error=str(exc);traceback.print_exc()
        finally:
            if session:
                tick=time.perf_counter()
                try:self.predictor.handle_request(dict(type='close_session',session_id=session));self.torch.cuda.synchronize()
                except Exception as exc:error=error or str(exc);traceback.print_exc()
                cleanup_seconds=time.perf_counter()-tick
        fatal=bool(error and (self.predictor is None or 'CUDA' in error or 'out of memory' in error.lower()))
        if fatal:atomic(self.root/'runtime.json',dict(state='failed',pid=os.getpid(),error=error))
        status('failed' if error else 'completed',error=error,seconds=time.perf_counter()-started,load_seconds=load_seconds,session_seconds=session_seconds,inference_seconds=infer_seconds,cleanup_seconds=cleanup_seconds,model_reused=reused,model_load_count=self.loads,runtime_pid=os.getpid(),max_gpu_mb=self.torch.cuda.max_memory_allocated()/1024**2 if self.predictor is not None else 0)
        if fatal:raise RuntimeError(error)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--bpe',required=True);args=p.parse_args()
    parent=os.getppid()
    if parent==1:raise SystemExit('Parent already exited')
    # PDEATHSIG follows the creating thread on Linux; a recycled HTTP thread
    # must not kill a warm model. Watch the actual parent process instead.
    def watch_parent():
        while True:
            if os.getppid()!=parent:os._exit(143)
            time.sleep(.5)
    threading.Thread(target=watch_parent,daemon=True).start()
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'services/vendor/sam3'))
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    engine=SamEngine(args.root.resolve(),args.checkpoint,args.bpe)
    for line in sys.stdin:
        jid=line.strip()
        if len(jid)!=32 or any(c not in '0123456789abcdef' for c in jid):raise ValueError('Invalid job id')
        folder=(args.root/jid).resolve()
        if not folder.is_relative_to(args.root.resolve()):raise ValueError('Invalid job folder')
        engine.run(folder)

if __name__=='__main__':main()
