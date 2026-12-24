"""専用SAM子プロセスを保持する．CPU側ではtorchを読み込まない．"""
import fcntl,json,os,subprocess,threading,time
from pathlib import Path

TERMINAL={'completed','failed'}

class ResidentSamRuntime:
    def __init__(self,settings,root,models,command=None):
        self.settings,self.root,self.models=settings,Path(root),Path(models)
        self.command=command or [str(settings.code_dir/'.venv-sam/bin/python'),'-u',str(settings.code_dir/'scripts/sam3_persistent_runner.py'),'--root',str(root),'--checkpoint',str(models/'sam3.pt'),'--bpe',str(models/'bpe_simple_vocab_16e6.txt.gz')]
        self.lock=threading.RLock();self.process=None;self.gpu_lock=None;self.active=None;self.jobs={}
        self.pause_file=self.root/'runtime.paused';self.info_file=self.root/'runtime.json'

    def live_pid(self):
        return self.process.pid if self.process and self.process.poll() is None else None

    def _write_status(self,job,**data):
        folder=job['folder'];path=folder/'status.json';temp=folder/'service-status.tmp'
        temp.write_text(json.dumps(data));temp.replace(path)

    def _read(self,job):
        path=job['folder']/'status.json'
        try:return json.loads(path.read_text())
        except (FileNotFoundError,json.JSONDecodeError):return dict(state='loading',frames=[],progress=0)

    def reap(self):
        if self.process and self.process.poll() is not None:
            if self.active:
                job=self.jobs[self.active]
                if self._read(job)['state'] not in TERMINAL:self._write_status(job,state='failed',frames=[],error='SAM常駐プロセスが終了しました．')
            if self.process.stdin:self.process.stdin.close()
            self.process=None
            if self.gpu_lock:self.gpu_lock.close();self.gpu_lock=None
        if self.active and self._read(self.jobs[self.active])['state'] in TERMINAL:self.active=None

    def info(self):
        with self.lock:
            self.reap();pid=self.live_pid();record={}
            try:record=json.loads(self.info_file.read_text())
            except (FileNotFoundError,json.JSONDecodeError):pass
            return dict(resident=bool(pid),runtime_pid=pid,model_loaded=bool(pid and record.get('pid')==pid and record.get('state')=='ready'),active=bool(self.active),paused=self.pause_file.exists())

    def _ensure_process(self):
        if self.live_pid():
            try:record=json.loads(self.info_file.read_text())
            except (FileNotFoundError,json.JSONDecodeError):record={}
            if record.get('pid')==self.live_pid() and record.get('state')=='failed':self.stop('SAMの異常後にプロセスを再構築します．',pause=False)
            else:return
        lock=(self.root/'gpu.lock').open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:lock.close();raise RuntimeError('別のSAMプロセスがGPUを使用中です．')
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',PYTHONPATH=str(self.settings.code_dir/'services/vendor/sam3'))
        try:
            with (self.root/'runtime.log').open('ab') as log:
                self.process=subprocess.Popen(self.command,cwd=self.settings.code_dir,env=env,stdin=subprocess.PIPE,stdout=log,stderr=log,text=True,bufsize=1)
            self.gpu_lock=lock
        except BaseException:lock.close();raise

    def submit(self,jid,folder,count):
        with self.lock:
            self.reap()
            if self.pause_file.exists():raise RuntimeError('SAMは管理者が手動停止しています．再開が必要です．')
            if self.active:raise RuntimeError('SAM推論が実行中です．')
            self._ensure_process();job=dict(folder=Path(folder),count=count,seen=time.monotonic());self.jobs[jid]=job;self.active=jid
            try:self.process.stdin.write(jid+'\n');self.process.stdin.flush()
            except (BrokenPipeError,OSError):
                self._write_status(job,state='failed',frames=[],error='SAMへの送信に失敗しました．');self.active=None;raise

    def get(self,jid):
        with self.lock:
            self.reap()
            if jid not in self.jobs:raise KeyError(jid)
            job=self.jobs[jid];job['seen']=time.monotonic();return job,self._read(job)

    def cleanup(self,jid,timeout=15):
        with self.lock:
            job,state=self.get(jid)
            if state['state'] in TERMINAL:return
            # The adapter has all frames before it calls DELETE on success.
            # Let final cleanup finish without turning a successful job into cancellation.
            if len(state.get('frames',[]))<job['count']:(job['folder']/'cancel').touch()
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            with self.lock:
                self.reap()
                if self._read(job)['state'] in TERMINAL:return
            time.sleep(.03)
        self.stop('SAMの中止が時間切れになりました．',pause=False)

    def stop(self,reason='管理者がSAMを手動停止しました．',pause=True):
        with self.lock:
            if pause:
                fd=os.open(self.pause_file,os.O_CREAT|os.O_WRONLY,0o600);os.close(fd)
            if self.process and self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(10)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait(10)
            if self.active:
                job=self.jobs[self.active]
                if self._read(job)['state'] not in TERMINAL:self._write_status(job,state='failed',frames=[],error=reason)
            self.reap();self.active=None

    def resume(self):
        with self.lock:self.pause_file.unlink(missing_ok=True)

    def monitor(self,gpu_probe):
        with self.lock:
            self.reap();jid=self.active;pid=self.live_pid()
            timed_out=bool(jid and time.monotonic()-self.jobs[jid]['seen']>90)
        if jid and gpu_probe([pid] if pid else [])['research_busy']:
            self.stop('他のGPU計算を検知したため，SAMだけを中断しました．',pause=False)
        elif timed_out:self.cleanup(jid)
