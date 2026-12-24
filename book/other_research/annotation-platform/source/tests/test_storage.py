import hashlib,json,sqlite3,unittest
from pathlib import Path
from unittest.mock import patch
import test_foundation
from backend.app.database import database
from backend.app.annotations import _RevisionStore, ConflictError
from backend.app.operations import Operations, bootstrap_first_admin
from backend.app.access import Authority
from backend.app.masks import SemanticMask

class MaskTests(unittest.TestCase):
 def test_pair_roundtrip(self):
  mask=SemanticMask(3,2,(0,1,2,65534,65535,1),(0,7,8,0,0,0))
  self.assertEqual(mask,SemanticMask.decode(mask.encode()))
 def test_invalid_pair(self):
  for args in [(0,1,(),()),(2,1,(1,),(0,)),(1,1,(65536,),(0,)),(1,1,(0,),(1,)),(1,1,(65534,),(1,)),(1,1,(65535,),(1,)),(1,1,(True,),(0,))]:
   with self.subTest(args=args),self.assertRaises(ValueError):SemanticMask(*args)
 def test_corruption(self):
  payload=SemanticMask(1,1,(1,),(0,)).encode()
  for p in (b'',payload[:5],payload[:-2],payload+b'extra',b'BAD!'+payload[4:]):
   with self.subTest(payload=p),self.assertRaises(ValueError):SemanticMask.decode(p)

class StorageTests(test_foundation.FoundationTests):
 def setUp(self):
  super().setUp();self.load()
  self.context=database(self.config);self.db,self.settings=self.context.__enter__()
  d=self.db
  for p in ('p','q'):
   d.execute('INSERT INTO projects(id,name) VALUES(?,?)',(p,p))
   d.execute("INSERT INTO media_versions VALUES(?,'m','video','test-source')",(p,))
   for f in ('f','other'):d.execute("INSERT INTO frames VALUES(?,?, 'm', ?,2,1)",(p,f,0 if f=='f' else 1))
   d.execute("INSERT INTO class_sets VALUES(?,'s',0)",(p,))
   for v in (1,2):
    d.execute('INSERT INTO class_registry VALUES(?,?,?)',(p,v,'class'+str(v)))
    d.execute("INSERT INTO classes VALUES(?,'s',?,?, '#00ff00')",(p,v,'class'+str(v)))
    d.execute("INSERT INTO objects VALUES(?,'m',?,?)",(p,v,v))
   d.execute("UPDATE class_sets SET sealed=1 WHERE project_id=?",(p,))
  self.authority=Authority();uid=bootstrap_first_admin(d,'test')
  self.actor=self.authority._issue_after_authentication(uid)
  self.repo=Operations(d,self.settings,self.authority)
  self.mask=SemanticMask(2,1,(1,2),(1,2))
 def tearDown(self):
  self.context.__exit__(None,None,None);super().tearDown()
 def save(self,**kw):
  args=dict(project='p',frame='f',class_set='s',mask=self.mask,objects={1:1,2:2})
  return self.repo.save(self.actor,**(args|kw))
 # 基盤の共通テストは別クラスで実行する．
 def test_revisions_are_immutable_and_old_pair_survives(self):
  first=self.save();second=self.save(expected_revision=first,mask=SemanticMask(2,1,(0,2),(0,2)))
  self.assertEqual(self.repo.read(self.actor,'p','f',first)[0],self.mask)
  self.assertEqual(self.repo.read(self.actor,'p','f',second)[1]['parent_id'],first)
  for sql in ("UPDATE revisions SET actor='x'",'DELETE FROM revisions','UPDATE objects SET class_value=2 WHERE id=1','DELETE FROM class_registry'):
   with self.subTest(sql=sql),self.assertRaises(sqlite3.IntegrityError):self.db.execute(sql)
 def test_stale_save_keeps_head(self):
  first=self.save()
  with database(self.config) as (other,settings):
   with self.assertRaises(ConflictError):Operations(other,settings,self.authority).save(self.actor,'p','f','s',self.mask,{1:1,2:2})
  self.assertEqual(self.db.execute("SELECT revision_id FROM heads WHERE project_id='p'").fetchone()[0],first)
 def test_catalog_and_dimensions_reject(self):
  for kw in (dict(mask=SemanticMask(1,1,(1,),(0,))),dict(mask=SemanticMask(2,1,(3,0),(0,0))),dict(objects={1:2,2:2}),dict(objects={8:1}),dict(class_set='absent'),dict(provenance=[])):
   with self.subTest(kw=kw),self.assertRaises(ValueError):self.save(**kw)
  self.assertEqual(self.db.execute('SELECT count(*) FROM revisions').fetchone()[0],0)
 def test_cross_project_and_frame_fk(self):
  rev=self.save()
  for args in (('q','f',rev),('p','other',rev)):
   with self.subTest(args=args),self.assertRaises(KeyError):self.repo.read(self.actor,*args)
  with self.assertRaises(sqlite3.IntegrityError):self.db.execute("INSERT INTO heads VALUES('q','f',?)",(rev,))
  with self.assertRaises(sqlite3.IntegrityError):self.db.execute("INSERT INTO heads VALUES('p','other',?)",(rev,))
 def test_class_set_sealed_and_reserved(self):
  for sql in ("INSERT INTO classes VALUES('p','s',3,'late','#ffffff')","UPDATE classes SET name='changed'","UPDATE class_sets SET sealed=0","DELETE FROM class_sets","INSERT INTO class_registry VALUES('p',65534,'bad')"):
   with self.subTest(sql=sql),self.assertRaises(sqlite3.IntegrityError):self.db.execute(sql)
 def test_failed_commit_preserves_old_head(self):
  first=self.save()
  self.db.execute("CREATE TRIGGER simulate_failure BEFORE INSERT ON revisions BEGIN SELECT RAISE(ABORT,'failure'); END;")
  with self.assertRaises(sqlite3.IntegrityError):self.save(expected_revision=first,mask=SemanticMask(2,1,(0,0),(0,0)))
  self.assertEqual(self.repo.read(self.actor,'p','f',first)[0],self.mask)
  self.assertEqual(self.db.execute("SELECT revision_id FROM heads WHERE project_id='p'").fetchone()[0],first)
  self.assertEqual(self.db.execute('SELECT count(*) FROM revisions').fetchone()[0],1)
 def test_blob_write_failure_rollback(self):
  with patch.object(_RevisionStore,'_put',side_effect=OSError('disk full')),self.assertRaises(OSError):self.save()
  self.assertEqual(self.db.execute('SELECT count(*) FROM heads').fetchone()[0],0)
 def test_blob_integrity(self):
  rev=self.save();mask,info=self.repo.read(self.actor,'p','f',rev)
  _RevisionStore(self.db,self.settings).blob_path(info['mask_hash']).write_bytes(b'corrupt')
  with self.assertRaises(ValueError):self.repo.read(self.actor,'p','f',rev)
 def test_blob_symlink_escape(self):
  (self.data/'annotations').symlink_to(self.protected/'data',target_is_directory=True)
  with self.assertRaises(ValueError):self.save()
 def test_reopen_schema(self):
  with database(self.config) as (db,s):self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0],6)
 def test_foreign_parent_rejected(self):
  first=self.save()
  with self.assertRaises(sqlite3.IntegrityError):
   self.db.execute("INSERT INTO revisions SELECT 'q','f','new',id,'s',mask_hash,objects_json,actor,provenance_json,created_at FROM revisions WHERE id=?",(first,))
 def test_db_sidecar_link_rejected(self):
  other=self.data/'other.sqlite3';self.load(database_path=str(other))
  Path(str(other)+'-wal').symlink_to(self.protected/'data'/'test.sqlite3-wal')
  with self.assertRaises(ValueError):
   with database(self.config):pass
  self.assertFalse(other.exists())
 def test_deduplication_and_pair_snapshot(self):
  first=self.save();second=self.save(expected_revision=first)
  self.assertNotEqual(first,second)
  self.assertEqual(len(list((self.data/'annotations').rglob('*.apsm'))),1)
  pair,record=self.repo.read(self.actor,'p','f',first)
  self.assertEqual(pair.owners,(1,2));self.assertEqual(json.loads(record['objects_json']),{'1':1,'2':2})
 def test_other_database_rejected(self):
  path=self.data/'foreign.sqlite3';foreign=sqlite3.connect(path);foreign.execute('CREATE TABLE foreign_data(x)');foreign.commit();foreign.close()
  self.load(database_path=str(path))
  before=path.read_bytes()
  with self.assertRaises(ValueError):
   with database(self.config):pass
  self.assertEqual(path.read_bytes(),before)

# 継承した基盤テストはDBを持たないFoundationTests側だけで実行する．
for name in list(vars(test_foundation.FoundationTests)):
 if name.startswith('test_') and name not in vars(StorageTests):setattr(StorageTests,name,None)
