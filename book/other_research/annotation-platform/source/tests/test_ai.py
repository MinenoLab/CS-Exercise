import json,hashlib,time,threading
from unittest.mock import patch
import test_web
from backend.app.database import database
from backend.app.ai import enqueue,run_once,apply,cancel,discard,delete_object
from backend.app.adapters import MockAdapter,Sam3Adapter
from backend.app.operations import Operations
from backend.app.annotations import _RevisionStore,ConflictError
from backend.app.access import AccessDenied
from backend.app.masks import SemanticMask
class AITests(test_web.WebTests):
 def setUp(self):
  super().setUp();self.mid=self.upload();self.jobdata=dict(media_id=self.mid,start=0,end=0,step=1,class_set=self.sid,class_value=1,points=[[1,1,1],[3,2,0]],model='mock')
 def job(self):
  with database(self.config) as (db,s):return enqueue(db,s,self.a,self.a._issue_after_authentication(self.uid),self.pid,self.jobdata)
 def test_candidates_apply_once(self):
  jid=self.job();self.assertTrue(run_once(self.config,MockAdapter()))
  with database(self.config) as (db,s):
   ctx=self.a._issue_after_authentication(self.uid);self.assertEqual(db.execute('SELECT count(*) FROM heads').fetchone()[0],0)
   out=apply(db,s,self.a,ctx,self.pid,jid,[0]);self.assertIn(0,out)
   m,r=Operations(db,s,self.a).read(ctx,self.pid,self.mid+':0',out[0]);self.assertIn(1,m.owners)
   with self.assertRaises(ConflictError):apply(db,s,self.a,ctx,self.pid,jid,[0])
 def test_cancel_before_and_during(self):
  jid=self.job()
  with database(self.config) as (db,s):cancel(db,self.a,self.a._issue_after_authentication(self.uid),self.pid,jid)
  self.assertFalse(run_once(self.config,MockAdapter()))
  jid=self.job();base=MockAdapter()
  class CancelAdapter:
   name='mock'
   def predict(inner,paths,request,job,check):
    with database(self.config) as (db,s):cancel(db,self.a,self.a._issue_after_authentication(self.uid),self.pid,jid)
    yield from base.predict(paths,request,job,check)
  run_once(self.config,CancelAdapter())
  with database(self.config) as (db,s):self.assertEqual(db.execute('SELECT state FROM ai_jobs WHERE id=?',(jid,)).fetchone()[0],'cancelled')
 def test_new_manual_revision_conflicts(self):
  jid=self.job();run_once(self.config,MockAdapter())
  with database(self.config) as (db,s):
   ctx=self.a._issue_after_authentication(self.uid);ops=Operations(db,s,self.a);rid=ops.save(ctx,self.pid,self.mid+':0',self.sid,SemanticMask(4,3,(1,)*12,(0,)*12),{})
   with self.assertRaises(ConflictError):apply(db,s,self.a,ctx,self.pid,jid,[0])
   self.assertEqual(db.execute('SELECT revision_id FROM heads').fetchone()[0],rid)
 def test_revoked_and_protected(self):
  with database(self.config) as (db,s):
   ctx=self.a._issue_after_authentication(self.eid);jid=enqueue(db,s,self.a,ctx,self.pid,self.jobdata)
  run_once(self.config,MockAdapter())
  with database(self.config) as (db,s):
   admin=self.a._issue_after_authentication(self.uid);Operations(db,s,self.a).set_member(admin,self.pid,self.eid,'viewer')
   with self.assertRaises(AccessDenied):apply(db,s,self.a,ctx,self.pid,jid,[0])
  jid=self.job();run_once(self.config,MockAdapter())
  with database(self.config) as (db,s):
   db.execute('INSERT INTO frame_edit_guards VALUES(?,?,1)',(self.pid,self.mid+':0'))
   with self.assertRaises(AccessDenied):apply(db,s,self.a,self.a._issue_after_authentication(self.uid),self.pid,jid,[0])
   self.assertEqual(db.execute('SELECT count(*) FROM heads').fetchone()[0],0)
 def test_preserve_manual_and_object_delete(self):
  with database(self.config) as (db,s):
   ctx=self.a._issue_after_authentication(self.uid);ops=Operations(db,s,self.a);ops.save(ctx,self.pid,self.mid+':0',self.sid,SemanticMask(4,3,(1,)+(0,)*11,(0,)*12),{})
  jid=self.job();run_once(self.config,MockAdapter())
  with database(self.config) as (db,s):
   ctx=self.a._issue_after_authentication(self.uid);ops=Operations(db,s,self.a);rid=apply(db,s,self.a,ctx,self.pid,jid,[0])[0]
   m,r=ops.read(ctx,self.pid,self.mid+':0',rid);self.assertEqual(m.owners[0],0)
   rid2=delete_object(ops,ctx,self.pid,self.mid,0,1,rid);m,r=ops.read(ctx,self.pid,self.mid+':0',rid2);self.assertEqual(m.classes[0],1);self.assertNotIn(1,m.owners)
 def test_discard_and_failure_and_gpu_disabled(self):
  with self.assertRaises(ValueError):Sam3Adapter('http://127.0.0.1:8000',True)
  with self.assertRaises(ValueError):Sam3Adapter('http://127.0.0.1:8002')
  jid=self.job();run_once(self.config,MockAdapter())
  with database(self.config) as (db,s):
   ctx=self.a._issue_after_authentication(self.uid);discard(db,self.a,ctx,self.pid,jid,[0])
   with self.assertRaises(ConflictError):apply(db,s,self.a,ctx,self.pid,jid,[0])
 def test_video_edit_mapping_boundary(self):
  test_web.WebTests.test_video_frames(self)
  with database(self.config) as (db,s):
   from backend.app.media import edit_media,mappings,frame_path
   row=db.execute('SELECT * FROM media_catalog WHERE frame_count=5').fetchone();mid=row['media_id'];path=s.data_dir/db.execute('SELECT source_key FROM media_versions WHERE id=?',(mid,)).fetchone()[0];before=hashlib.sha256(path.read_bytes()).hexdigest();ctx=self.a._issue_after_authentication(self.uid)
   new=edit_media(db,s,self.a,ctx,self.pid,mid,[[0,1],[3,4]],'cut');mapping=mappings(db,self.pid,new)
   self.assertEqual([r['source_index'] for r in mapping],[0,1,3,4]);self.assertNotEqual(mapping[1]['segment'],mapping[2]['segment']);self.assertTrue(all(r['pts'] is not None for r in mapping));self.assertTrue(frame_path(db,s,self.pid,new,2).is_file());self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)
   d=self.jobdata|dict(media_id=new,end=3,points=[[1,1,1]])
   jid=enqueue(db,s,self.a,ctx,self.pid,d);request=json.loads(db.execute('SELECT request_json FROM ai_jobs WHERE id=?',(jid,)).fetchone()[0]);self.assertEqual(request['indices'],[0,1])
 def test_multi_apply_rollback_and_cancel_completed(self):
  test_web.WebTests.test_video_frames(self)
  with database(self.config) as (db,s):
   mid=db.execute('SELECT media_id FROM media_catalog WHERE frame_count=5').fetchone()[0];ctx=self.a._issue_after_authentication(self.uid)
   jid=enqueue(db,s,self.a,ctx,self.pid,self.jobdata|dict(media_id=mid,end=4,step=1))
  run_once(self.config,MockAdapter())
  with database(self.config) as (db,s):
   ops=Operations(db,s,self.a);rid=ops.save(ctx,self.pid,mid+':4',self.sid,SemanticMask(16,16,(1,)*256,(0,)*256),{})
   with self.assertRaises(ConflictError):apply(db,s,self.a,ctx,self.pid,jid,[0,4])
   self.assertEqual(db.execute('SELECT count(*) FROM heads').fetchone()[0],1)
   self.assertEqual(db.execute("SELECT count(*) FROM ai_candidates WHERE state='applied'").fetchone()[0],0)
   cancel(db,self.a,ctx,self.pid,jid)
   with self.assertRaises(ConflictError):apply(db,s,self.a,ctx,self.pid,jid,[0])
 def test_failed_model_leaves_head_unchanged(self):
  jid=self.job()
  class Broken:
   name='mock'
   def predict(inner,*args):raise ValueError('simulated inference failure')
  run_once(self.config,Broken())
  with database(self.config) as (db,s):
   self.assertEqual(db.execute('SELECT state FROM ai_jobs WHERE id=?',(jid,)).fetchone()[0],'failed')
   self.assertEqual(db.execute('SELECT count(*) FROM heads').fetchone()[0],0)
 def test_ai_api_preview_discard_access(self):
  r=self.post(f'/projects/{self.pid}/jobs',self.jobdata);self.assertEqual(r.status_code,200,r.text);jid=r.json()['id'];run_once(self.config,MockAdapter())
  path=f'/projects/{self.pid}/jobs/{jid}'
  preview=self.client.get('/api'+path+'/candidates/0');self.assertEqual(preview.status_code,200)
  self.assertEqual(self.client.get(f'/api/projects/{self.other}/jobs/{jid}').status_code,404)
  self.assertEqual(self.post(path+'/discard',{'frames':[0]}).status_code,200)
  self.assertEqual(self.post(path+'/apply',{'frames':[0]}).status_code,409)
 def test_sam3_http_contract_mock_only(self):
  import httpx
  requests=[]
  def handle(request):
   requests.append(request.url.path)
   if request.url.path.endswith('/init'):data={'session_id':'fake-session'}
   elif request.url.path.endswith('/prompt'):data={'masks':[{'shape_type':'polygon','points':[[0,0],[2,0],[2,2],[0,2]]}]}
   else:data={}
   return httpx.Response(200,json={'success':True,'data':data})
  original=httpx.Client
  def client(*args,**kw):kw['transport']=httpx.MockTransport(handle);return original(*args,**kw)
  from backend.app.media import frame_path
  with database(self.config) as (db,s):path=frame_path(db,s,self.pid,self.mid,0)
  with patch('httpx.Client',client):
   masks=list(Sam3Adapter('http://127.0.0.1:8002',True).predict([path],{'width':4,'height':3,'points':[[1,1,1]]},{'object_id':7,'class_value':1},lambda:None))
  self.assertIn(7,masks[0].owners);self.assertIn('/v1/video/cleanup/fake-session',requests)
 def test_delete_one_object_preserves_other(self):
  with database(self.config) as (db,s):
   for obj in (1,2):db.execute('INSERT INTO objects VALUES(?,?,?,?)',(self.pid,self.mid,obj,1))
   ctx=self.a._issue_after_authentication(self.uid);ops=Operations(db,s,self.a)
   rid=ops.save(ctx,self.pid,self.mid+':0',self.sid,SemanticMask(4,3,(1,1)+(0,)*10,(1,2)+(0,)*10),{1:1,2:1})
   rid=delete_object(ops,ctx,self.pid,self.mid,0,1,rid);mask,row=ops.read(ctx,self.pid,self.mid+':0',rid)
   self.assertEqual(mask.classes[:2],(0,1));self.assertEqual(mask.owners[:2],(0,2))
 def test_queue_double_claim(self):
  jid=self.job();entered=threading.Event();release=threading.Event();base=MockAdapter()
  class Slow:
   name='mock'
   def predict(inner,*args):
    entered.set();release.wait(5);yield from base.predict(*args)
  thread=threading.Thread(target=lambda:run_once(self.config,Slow()));thread.start();self.assertTrue(entered.wait(5))
  try:self.assertFalse(run_once(self.config,MockAdapter()))
  finally:release.set();thread.join(8)
  self.assertFalse(thread.is_alive())
 def seeded_video(self):
  test_web.WebTests.test_video_frames(self)
  with database(self.config) as (db,s):
   mid=db.execute('SELECT media_id FROM media_catalog WHERE frame_count=5').fetchone()[0];ctx=self.a._issue_after_authentication(self.uid)
   mask=SemanticMask(16,16,(1,)+(0,)*255,(0,)*256)
   rid=Operations(db,s,self.a).save(ctx,self.pid,mid+':0',self.sid,mask,{})
  return mid,rid,ctx,self.jobdata|dict(media_id=mid,end=4,step=1,seed_revision=rid)
 def test_tracking_seed_valid_preserves_start(self):
  mid,rid,ctx,d=self.seeded_video()
  with database(self.config) as (db,s):jid=enqueue(db,s,self.a,ctx,self.pid,d)
  self.assertTrue(run_once(self.config,MockAdapter()))
  with database(self.config) as (db,s):
   apply(db,s,self.a,ctx,self.pid,jid,[1,2,3,4])
   self.assertEqual(db.execute('SELECT revision_id FROM heads WHERE frame_id=?',(mid+':0',)).fetchone()[0],rid)
   self.assertEqual(db.execute('SELECT count(*) FROM heads WHERE project_id=?',(self.pid,)).fetchone()[0],5)
   self.assertEqual(json.loads(db.execute('SELECT request_json FROM ai_jobs WHERE id=?',(jid,)).fetchone()[0])['seed_revision'],rid)
 def test_tracking_rejects_missing_or_wrong_seed(self):
  mid,rid,ctx,d=self.seeded_video()
  with database(self.config) as (db,s):
   for seed in (None,'',3,[],{},'unknown-revision'):
    with self.subTest(seed=seed):
     before=[tuple(r) for r in db.execute('SELECT * FROM heads')]
     with self.assertRaises((ValueError,ConflictError)):enqueue(db,s,self.a,ctx,self.pid,d|dict(seed_revision=seed))
     self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM heads')],before)
     self.assertEqual(db.execute('SELECT count(*) FROM ai_jobs').fetchone()[0],0)
     self.assertEqual(db.execute('SELECT count(*) FROM objects WHERE media_id=?',(mid,)).fetchone()[0],0)
 def test_tracking_changed_seed_rejects_following_save(self):
  mid,rid,ctx,d=self.seeded_video()
  with database(self.config) as (db,s):jid=enqueue(db,s,self.a,ctx,self.pid,d)
  run_once(self.config,MockAdapter())
  with database(self.config) as (db,s):
   newer=Operations(db,s,self.a).save(ctx,self.pid,mid+':0',self.sid,SemanticMask(16,16,(0,)*256,(0,)*256),{},rid)
   with self.assertRaises(ConflictError):apply(db,s,self.a,ctx,self.pid,jid,[1,2,3,4])
   self.assertEqual(db.execute('SELECT revision_id FROM heads WHERE frame_id=?',(mid+':0',)).fetchone()[0],newer)
   self.assertEqual(db.execute('SELECT count(*) FROM heads WHERE project_id=?',(self.pid,)).fetchone()[0],1)
   self.assertEqual(db.execute("SELECT count(*) FROM ai_candidates WHERE job_id=? AND state='applied'",(jid,)).fetchone()[0],0)
 def test_tracking_seed_changed_between_prepare_and_commit(self):
  mid,rid,ctx,d=self.seeded_video()
  with database(self.config) as (db,s):jid=enqueue(db,s,self.a,ctx,self.pid,d)
  run_once(self.config,MockAdapter());original=_RevisionStore.prepare;changed=[]
  def replace_seed(repo,*args,**kwargs):
   prepared=original(repo,*args,**kwargs)
   if not changed:
    changed.append(True)
    with database(self.config) as (other,settings):Operations(other,settings,self.a).save(ctx,self.pid,mid+':0',self.sid,SemanticMask(16,16,(0,)*256,(0,)*256),{},rid)
   return prepared
  with database(self.config) as (db,s):
   with patch.object(_RevisionStore,'prepare',replace_seed):
    with self.assertRaises(ConflictError):apply(db,s,self.a,ctx,self.pid,jid,[1,2,3,4])
   self.assertTrue(changed)
   self.assertEqual(db.execute('SELECT count(*) FROM heads WHERE project_id=?',(self.pid,)).fetchone()[0],1)
   self.assertEqual(db.execute("SELECT count(*) FROM ai_candidates WHERE job_id=? AND state='applied'",(jid,)).fetchone()[0],0)

for name in vars(test_web.WebTests):
 if name.startswith('test_') and name not in vars(AITests):setattr(AITests,name,None)
