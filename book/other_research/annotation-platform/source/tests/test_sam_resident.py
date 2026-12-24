import base64,io,json,os,sys,threading,time,unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import test_foundation
from backend.app.sam_service import create_sam_service
from backend.app.sam_runtime import ResidentSamRuntime

FAKE='''import sys,json,os,time
from pathlib import Path
from PIL import Image
root=Path(sys.argv[1]);loads=0
def write(path,data):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data));temp.replace(path)
for line in sys.stdin:
 folder=root/line.strip();request=json.loads((folder/'request.json').read_text())
 if not loads:
  loads=1;write(root/'runtime.json',dict(pid=os.getpid(),state='ready',model_load_count=loads))
 if (root/'test.fatal').exists():
  write(root/'runtime.json',dict(state='failed',pid=os.getpid()));write(folder/'status.json',dict(state='failed',frames=[],error='fatal'));continue
 write(folder/'status.json',dict(state='loading',frames=[],progress=0))
 while (root/'test.wait').exists() and not (folder/'cancel').exists():time.sleep(.005)
 if (folder/'cancel').exists():
  write(folder/'status.json',dict(state='failed',frames=[],error='cancelled'));continue
 for n in range(request['count']):
  im=Image.new('L',(request['width'],request['height']));x,y,label=request['points'][0];im.putpixel((int(x),int(y)),255);im.save(folder/'masks'/f'{n}.png')
 write(folder/'status.json',dict(state='completed',frames=list(range(request['count'])),progress=1,model_load_count=loads,runtime_pid=os.getpid()))
'''

class ResidentSamTests(unittest.TestCase):
 def setUp(self):
  self.f=test_foundation.FoundationTests();self.f.setUp();self.f.load();self.fake=self.f.base/'fake.py';self.fake.write_text(FAKE);self.busy=False
  def factory(s,root,models):return ResidentSamRuntime(s,root,models,command=[sys.executable,'-u',str(self.fake),str(root)])
  self.probe=lambda ignored=():dict(research_busy=self.busy,free_mb=30000,reason='research busy' if self.busy else '')
  self.factory=factory;self.app=create_sam_service(self.f.config,runtime_factory=factory,gpu_probe=self.probe,gpu_options={'gpu_enabled':True,'allocation':'test only, no GPU'});self.client=TestClient(self.app);self.client.__enter__()
  self.runtime=self.app.state.sam_runtime;self.headers={'Authorization':'Bearer '+(self.f.data/'models/sam3/service.token').read_text()}
  image=io.BytesIO();Image.new('RGB',(8,6)).save(image,format='PNG');self.data=dict(frames=[base64.b64encode(image.getvalue()).decode()],points=[[1,2,1]],object_id=1)
 def tearDown(self):
  self.client.__exit__(None,None,None);self.f.tearDown()
 def submit(self,**updates):
  r=self.client.post('/jobs',json=self.data|updates,headers=self.headers);self.assertEqual(r.status_code,200,r.text);return r.json()['id']
 def done(self,jid):
  deadline=time.monotonic()+8
  while time.monotonic()<deadline:
   r=self.client.get('/jobs/'+jid,headers=self.headers);self.assertEqual(r.status_code,200);s=r.json()
   if s['state'] in ('failed','completed'):return s
   time.sleep(.01)
  self.fail('fake runtime did not finish')
 def test_model_process_reused_and_requests_isolated(self):
  self.assertFalse(self.runtime.info()['resident']);first=self.submit();state=self.done(first);pid=state['runtime_pid']
  self.assertEqual(state['state'],'completed');self.client.delete('/jobs/'+first,headers=self.headers)
  self.assertEqual(self.runtime.live_pid(),pid)
  second=self.submit(points=[[5,4,1]],object_id=9);state2=self.done(second);self.client.delete('/jobs/'+second,headers=self.headers)
  self.assertEqual(state2['runtime_pid'],pid);self.assertEqual(state2['model_load_count'],1);self.assertTrue(self.runtime.info()['model_loaded'])
  im=Image.open(io.BytesIO(self.client.get(f'/jobs/{second}/frames/0',headers=self.headers).content))
  self.assertEqual(im.getpixel((5,4)),255);self.assertEqual(im.getpixel((1,2)),0)
  # No idle model teardown; watchdogs apply only to active work.
  self.runtime.monitor(self.probe);self.assertEqual(self.runtime.live_pid(),pid)
 def test_stop_pause_resume_and_authentication(self):
  first=self.submit();pid=self.done(first)['runtime_pid'];self.client.delete('/jobs/'+first,headers=self.headers)
  self.assertEqual(self.client.post('/runtime/stop').status_code,401);self.assertEqual(self.runtime.live_pid(),pid)
  self.assertEqual(self.client.post('/runtime/stop',headers=self.headers).status_code,200);self.assertIsNone(self.runtime.live_pid());self.assertTrue(self.runtime.pause_file.exists())
  self.assertEqual(self.client.post('/jobs',json=self.data,headers=self.headers).status_code,503)
  self.client.post('/runtime/resume',headers=self.headers);self.assertFalse(self.runtime.pause_file.exists());self.assertFalse(self.runtime.info()['resident'])
  second=self.submit();new=self.done(second)['runtime_pid'];self.assertNotEqual(new,pid)
 def test_resident_gpu_lock_blocks_second_service(self):
  first=self.submit();pid=self.done(first)['runtime_pid'];self.client.delete('/jobs/'+first,headers=self.headers)
  other=create_sam_service(self.f.config,runtime_factory=self.factory,gpu_probe=self.probe,gpu_options={'gpu_enabled':True,'allocation':'test only'})
  with TestClient(other) as client:
   self.assertEqual(client.post('/jobs',json=self.data,headers=self.headers).status_code,409)
  self.assertEqual(self.runtime.live_pid(),pid)
 def test_cancellation_keeps_process(self):
  (self.runtime.root/'test.wait').touch();jid=self.submit();pid=self.runtime.live_pid()
  self.client.delete('/jobs/'+jid,headers=self.headers);self.assertEqual(self.done(jid)['state'],'failed');self.assertEqual(self.runtime.live_pid(),pid)
  (self.runtime.root/'test.wait').unlink();next_job=self.submit();self.assertEqual(self.done(next_job)['runtime_pid'],pid)
 def test_other_research_blocks_and_interrupts_only_sam(self):
  self.busy=True;self.assertEqual(self.client.post('/jobs',json=self.data,headers=self.headers).status_code,409);self.assertFalse(self.runtime.info()['resident'])
  self.busy=False;(self.runtime.root/'test.wait').touch();jid=self.submit();self.busy=True;self.runtime.monitor(self.probe)
  self.assertIsNone(self.runtime.live_pid());self.assertEqual(self.done(jid)['state'],'failed');self.assertFalse(self.runtime.pause_file.exists())
 def test_concurrent_submission_is_serial(self):
  (self.runtime.root/'test.wait').touch();barrier=threading.Barrier(2)
  def post():barrier.wait(5);return self.client.post('/jobs',json=self.data,headers=self.headers).status_code
  with ThreadPoolExecutor(2) as pool:results=list(pool.map(lambda _:post(),range(2)))
  self.assertEqual(sorted(results),[200,409])
 def test_invalid_input_no_worker_and_shutdown_releases_pid(self):
  for data in ([],self.data|dict(points=[]),self.data|dict(points=[[99,0,1]])):
   self.assertEqual(self.client.post('/jobs',json=data,headers=self.headers).status_code,400)
  self.assertFalse(self.runtime.info()['resident']);jid=self.submit();self.done(jid);self.assertIsNotNone(self.runtime.live_pid());self.runtime.stop(pause=False);self.assertIsNone(self.runtime.live_pid())

 def test_failed_runtime_is_rebuilt_before_next_job(self):
  (self.runtime.root/'test.fatal').touch();jid=self.submit();self.assertEqual(self.done(jid)['state'],'failed');old=self.runtime.live_pid()
  (self.runtime.root/'test.fatal').unlink();next_job=self.submit();state=self.done(next_job);self.assertEqual(state['state'],'completed');self.assertNotEqual(state['runtime_pid'],old)
