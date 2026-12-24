import json,sqlite3
import test_ai
from backend.app.database import database
from backend.app.operations import Operations
from backend.app.reviews import make_set,record,approve,request_reedit,accept_reedit,status
from backend.app.masks import SemanticMask
from backend.app.access import AccessDenied
from backend.app.annotations import ConflictError
class ReviewTests(test_ai.AITests):
 def setUp(self):
  super().setUp();self.ctx=self.a._issue_after_authentication(self.uid)
 def setup_review(self,empty=False,undecided=False):
  with database(self.config) as (db,s):
   self.setid=make_set(db,self.a,self.ctx,self.pid,self.mid,self.sid,1)
   self.rid=Operations(db,s,self.a).save(self.ctx,self.pid,self.mid+':0',self.sid,SemanticMask(4,3,((65534 if undecided else (0 if empty else 1)),)*12,(0,)*12),{})
 def confirmed(self,empty=False):
  self.setup_review(empty)
  with database(self.config) as (db,s):record(db,s,self.a,self.ctx,self.pid,self.mid,0,self.rid,empty);return approve(db,self.a,self.ctx,self.pid,self.mid)
 def test_missing_and_no_target(self):
  self.setup_review(True)
  with database(self.config) as (db,s):
   with self.assertRaises(ConflictError):approve(db,self.a,self.ctx,self.pid,self.mid)
   with self.assertRaises(ValueError):record(db,s,self.a,self.ctx,self.pid,self.mid,0,self.rid)
   record(db,s,self.a,self.ctx,self.pid,self.mid,0,self.rid,True);vid=approve(db,self.a,self.ctx,self.pid,self.mid)
   self.assertTrue(json.loads(db.execute('SELECT snapshot FROM approved_versions WHERE id=?',(vid,)).fetchone()[0])[0]['no_target'])
 def test_immutable_reedit_and_undo(self):
  vid=self.confirmed()
  with database(self.config) as (db,s):
   original=db.execute('SELECT snapshot FROM approved_versions WHERE id=?',(vid,)).fetchone()[0]
   with self.assertRaises(AccessDenied):Operations(db,s,self.a).save(self.ctx,self.pid,self.mid+':0',self.sid,SemanticMask(4,3,(1,)*12,(0,)*12),{},self.rid)
   for sql in ("UPDATE approved_versions SET snapshot='[]'","DELETE FROM approved_versions","INSERT OR REPLACE INTO approved_versions SELECT * FROM approved_versions"):
    with self.assertRaises(sqlite3.IntegrityError):db.execute(sql)
   request=request_reedit(db,self.a,self.ctx,self.pid,self.mid,'修正')
   with self.assertRaises(AccessDenied):accept_reedit(db,self.a,self.a._issue_after_authentication(self.eid),self.pid,request)
   accept_reedit(db,self.a,self.ctx,self.pid,request);make_set(db,self.a,self.ctx,self.pid,self.mid,self.sid,1)
   with self.assertRaises(ConflictError):approve(db,self.a,self.ctx,self.pid,self.mid)
   self.assertEqual(db.execute('SELECT snapshot FROM approved_versions WHERE id=?',(vid,)).fetchone()[0],original)
 def test_dirty_job_and_permission(self):
  self.setup_review()
  with database(self.config) as (db,s):
   record(db,s,self.a,self.ctx,self.pid,self.mid,0,self.rid)
   db.execute('INSERT INTO edit_presence VALUES(?,?,?,?,1,0)',(self.pid,self.mid,'test',self.uid))
   with self.assertRaises(ConflictError):approve(db,self.a,self.ctx,self.pid,self.mid)
   db.execute('DELETE FROM edit_presence')
   from backend.app.ai import enqueue
   enqueue(db,s,self.a,self.ctx,self.pid,self.jobdata)
   with self.assertRaises(ConflictError):approve(db,self.a,self.ctx,self.pid,self.mid)
   with self.assertRaises(AccessDenied):approve(db,self.a,self.a._issue_after_authentication(self.eid),self.pid,self.mid)
 def test_undecided_and_changed_head(self):
  self.setup_review(undecided=True)
  with database(self.config) as (db,s):
   with self.assertRaises(ValueError):record(db,s,self.a,self.ctx,self.pid,self.mid,0,self.rid,True)
 def test_approval_races_save(self):
  import threading
  self.setup_review()
  with database(self.config) as (db,s):record(db,s,self.a,self.ctx,self.pid,self.mid,0,self.rid)
  barrier=threading.Barrier(2);results=[]
  def save():
   try:
    with database(self.config) as (db,s):
     barrier.wait(5);Operations(db,s,self.a).save(self.ctx,self.pid,self.mid+':0',self.sid,SemanticMask(4,3,(0,)*12,(0,)*12),{},self.rid)
    results.append('saved')
   except AccessDenied:results.append('locked')
  def approval():
   try:
    with database(self.config) as (db,s):barrier.wait(5);approve(db,self.a,self.ctx,self.pid,self.mid)
    results.append('approved')
   except ConflictError:results.append('stale')
  threads=[threading.Thread(target=save),threading.Thread(target=approval)]
  for t in threads:t.start()
  for t in threads:t.join(8);self.assertFalse(t.is_alive())
  self.assertTrue(sorted(results) in [sorted(['saved','stale']),sorted(['approved','locked'])],results)
  with database(self.config) as (db,s):
   for row in db.execute('SELECT snapshot FROM approved_versions'):self.assertEqual(json.loads(row[0])[0]['revision_id'],self.rid)
 def test_multi_frame_confirmation(self):
  import test_web
  test_web.WebTests.test_video_frames(self)
  with database(self.config) as (db,s):
   mid=db.execute('SELECT media_id FROM media_catalog WHERE frame_count=5').fetchone()[0];make_set(db,self.a,self.ctx,self.pid,mid,self.sid,2);ops=Operations(db,s,self.a)
   for n in (0,2,4):
    rid=ops.save(self.ctx,self.pid,mid+':'+str(n),self.sid,SemanticMask(16,16,(0,)*256,(0,)*256),{});record(db,s,self.a,self.ctx,self.pid,mid,n,rid,True)
   approve(db,self.a,self.ctx,self.pid,mid);self.assertEqual(status(db,self.a,self.ctx,self.pid,mid)['confirmed'],3)
 def test_manual_video_lock_blocks_edits_and_only_managers_unlock(self):
  import test_web
  from backend.app.media import edit_media
  from backend.app.reviews import set_video_lock
  from backend.app.ai import enqueue
  test_web.WebTests.test_video_frames(self)
  with database(self.config) as (db,s):
   mid=db.execute('SELECT media_id FROM media_catalog WHERE frame_count=5').fetchone()[0]
   editor=self.a._issue_after_authentication(self.eid)
   ops=Operations(db,s,self.a)
   mask=SemanticMask(16,16,(0,)*256,(0,)*256)
   payload=dict(media_id=mid,start=0,end=1,step=1,class_set=self.sid,class_value=1,points=[[1,1,1]])
   set_video_lock(db,self.a,self.ctx,self.pid,mid,True)
   self.assertTrue(status(db,self.a,editor,self.pid,mid)['locked'])
   self.assertIsNone(db.execute('SELECT 1 FROM approved_versions WHERE media_id=?',(mid,)).fetchone())
   with self.assertRaises(AccessDenied):set_video_lock(db,self.a,editor,self.pid,mid,False)
   with self.assertRaises(AccessDenied):ops.save(editor,self.pid,mid+':4',self.sid,mask,{})
   with self.assertRaises(AccessDenied):edit_media(db,s,self.a,editor,self.pid,mid,[[0,1]],'cut')
   with self.assertRaises(AccessDenied):enqueue(db,s,self.a,editor,self.pid,payload)
   set_video_lock(db,self.a,self.ctx,self.pid,mid,False)
   self.assertFalse(status(db,self.a,editor,self.pid,mid)['locked'])
   self.assertTrue(ops.save(editor,self.pid,mid+':4',self.sid,mask,{}))

for name in vars(test_ai.AITests):
 if name.startswith('test_') and name not in vars(ReviewTests):setattr(ReviewTests,name,None)
