import sqlite3,threading
from pathlib import Path
from unittest.mock import patch
import test_access
from backend.app.database import database
from backend.app.annotations import _RevisionStore,ConflictError
from backend.app.access import AccessDenied
from backend.app.operations import Operations,bootstrap_first_admin

class SecurityTests(test_access.AccessTests):
 def test_invalid_projects_all_actions(self):
  before=list(self.db.iterdump())
  for user in (self.admin,self.editor):
   for p in (None,'', ' ',42,[],{},'absent'):
    for action in ('view','edit','manage','labels','review','approve_reedit','export'):
     with self.subTest(p=p,action=action),self.assertRaises(AccessDenied):self.ops.check(user,p,action)
  self.assertEqual(before,list(self.db.iterdump()))
 def test_replace_upsert_and_connection_settings(self):
  self.save()
  for recursive in (0,1):
   self.db.execute(f'PRAGMA recursive_triggers={recursive}')
   for table in ('users','revisions','class_sets','class_registry','classes','revision_actors','revision_requirements','objects','frames','media_versions'):
    row=self.db.execute(f'SELECT * FROM {table} LIMIT 1').fetchone()
    if row is None:continue
    columns=[r[1] for r in self.db.execute(f'PRAGMA table_info({table})')]
    placeholders=','.join('?' for _ in row)
    for sql in (f'INSERT OR REPLACE INTO {table} VALUES({placeholders})',f'INSERT INTO {table} VALUES({placeholders}) ON CONFLICT DO UPDATE SET {columns[-1]}=excluded.{columns[-1]}'):
     before=list(self.db.iterdump())
     with self.subTest(table=table,recursive=recursive),self.assertRaises(sqlite3.IntegrityError):self.db.execute(sql,tuple(row))
     self.assertEqual(before,list(self.db.iterdump()))
  with database(self.config) as (db,s):self.assertEqual(db.execute('PRAGMA recursive_triggers').fetchone()[0],1)
 def test_last_active_manager(self):
  self.ops.set_member(self.admin,self.project,self.editor_id,'manager')
  self.ops.set_member(self.admin,self.project,self.admin_id,None)
  with self.assertRaises(ValueError):self.ops.update_user(self.admin,self.editor_id,active=False)
  with self.assertRaises(ValueError):self.ops.set_member(self.admin,self.project,self.editor_id,'viewer')
  self.ops.set_member(self.admin,self.project,self.admin_id,'manager')
  self.ops.update_user(self.admin,self.editor_id,active=False)
  with self.assertRaises(ValueError):self.ops.set_member(self.admin,self.project,self.admin_id,None)
 def test_direct_save_no_permit(self):
  before=list(self.db.iterdump())
  for grant in (self.admin_id,object(),None):
   with self.assertRaises(AccessDenied):_RevisionStore(self.db,self.settings).save(self.project,'f',self.sid,self.mask,{},grant)
  self.assertEqual(before,list(self.db.iterdump()))
 def test_attribution_required_at_commit(self):
  # 有効利用者IDでも帰属がなければコミットできない（既存旧版は対象外）．
  self.db.execute('BEGIN')
  try:
   self.db.execute("INSERT INTO revisions VALUES(?,?,?,NULL,?,?,'{}',?,'{}','test')",(self.project,'f','incomplete',self.sid,'0'*64,self.editor_id))
   with self.assertRaises(sqlite3.IntegrityError):self.db.execute('COMMIT')
  finally:self.db.execute('ROLLBACK')
  self.assertEqual(self.db.execute('SELECT count(*) FROM revisions').fetchone()[0],0)
 def test_commit_failure_preserves_head(self):
  first=self.save()
  self.db.executescript("CREATE TABLE force_commit_failure(x TEXT REFERENCES users(id) DEFERRABLE INITIALLY DEFERRED) STRICT; CREATE TRIGGER fail_commit AFTER INSERT ON revision_actors BEGIN INSERT INTO force_commit_failure VALUES('missing-user'); END;")
  with self.assertRaises(sqlite3.IntegrityError):self.save(expected_revision=first)
  self.assertEqual(self.db.execute('SELECT revision_id FROM heads').fetchone()[0],first)
  self.assertEqual(self.db.execute('SELECT count(*) FROM revisions').fetchone()[0],1)
  self.assertFalse(self.db.in_transaction)
 def test_prepare_revocation_before_commit(self):
  original=_RevisionStore.prepare
  def prepare(repo,*a,**kw):
   result=original(repo,*a,**kw)
   with database(self.config) as (db,s):Operations(db,s,self.authority).set_member(self.admin,self.project,self.editor_id,None)
   return result
  with patch.object(_RevisionStore,'prepare',prepare),self.assertRaises(AccessDenied):self.save()
  self.assertEqual(self.db.execute('SELECT count(*) FROM heads').fetchone()[0],0)
 def test_save_first_then_permission_change(self):
  busy=threading.Event();release=threading.Event();errors=[]
  def revoke():
   try:
    with database(self.config) as (db,s):
     db.execute('PRAGMA busy_timeout=0');ops=Operations(db,s,self.authority)
     try:ops.set_member(self.admin,self.project,self.editor_id,None)
     except sqlite3.OperationalError as exc:
      if 'locked' not in str(exc):raise
      busy.set()
     else:raise AssertionError('書込ロックが保持されていない')
     if not release.wait(5):raise AssertionError('同期タイムアウト')
     ops.set_member(self.admin,self.project,self.editor_id,None)
   except BaseException as exc:errors.append(exc);busy.set()
  original=_RevisionStore.save
  def saving(repo,*a,**kw):
   t=threading.Thread(target=revoke);self.thread=t;t.start()
   if not busy.wait(5):raise AssertionError('ロック試行タイムアウト')
   return original(repo,*a,**kw)
  try:
   with patch.object(_RevisionStore,'save',saving):self.save()
  finally:release.set()
  self.thread.join(5);self.assertFalse(self.thread.is_alive());self.assertEqual(errors,[])
  with self.assertRaises(AccessDenied):self.save()
 def test_real_simultaneous_saves(self):
  barrier=threading.Barrier(2);results=[];original=_RevisionStore.prepare
  def prepared(repo,*a,**kw):
   result=original(repo,*a,**kw);barrier.wait(5);return result
  def save():
   try:
    with database(self.config) as (db,s):Operations(db,s,self.authority).save(self.editor,self.project,'f',self.sid,self.mask,{})
    results.append('ok')
   except ConflictError:results.append('conflict')
   except BaseException as e:results.append(type(e).__name__)
  with patch.object(_RevisionStore,'prepare',prepared):
   threads=[threading.Thread(target=save) for _ in range(2)]
   for t in threads:t.start()
   for t in threads:t.join(8);self.assertFalse(t.is_alive())
  self.assertCountEqual(results,['ok','conflict'])
 def test_concurrent_project_manager_demotion(self):
  for uid in (self.editor_id,self.viewer_id):self.ops.set_member(self.admin,self.project,uid,'manager')
  self.ops.set_member(self.admin,self.project,self.admin_id,None)
  barrier=threading.Barrier(2);results=[]
  def demote(uid):
   try:
    with database(self.config) as (db,settings):
     barrier.wait(5);Operations(db,settings,self.authority).set_member(self.admin,self.project,uid,'viewer')
    results.append('ok')
   except ValueError:results.append('denied')
  ts=[threading.Thread(target=demote,args=(uid,)) for uid in (self.editor_id,self.viewer_id)]
  for t in ts:t.start()
  for t in ts:t.join(8);self.assertFalse(t.is_alive())
  self.assertCountEqual(results,['ok','denied'])
 def test_concurrent_admin_disable(self):
  self.ops.update_user(self.admin,self.editor_id,system_admin=True)
  barrier=threading.Barrier(2);results=[]
  def disable(ctx,uid):
   try:
    with database(self.config) as (db,s):
     barrier.wait(5);Operations(db,s,self.authority).update_user(ctx,uid,active=False)
    results.append('ok')
   except (ValueError,AccessDenied):results.append('denied')
   except BaseException as e:results.append(type(e).__name__)
  ts=[threading.Thread(target=disable,args=(self.admin,self.editor_id)),threading.Thread(target=disable,args=(self.editor,self.admin_id))]
  for t in ts:t.start()
  for t in ts:t.join(8);self.assertFalse(t.is_alive())
  self.assertCountEqual(results,['ok','denied'])
  self.assertGreaterEqual(self.db.execute('SELECT count(*) FROM users WHERE active=1 AND system_admin=1').fetchone()[0],1)

for name in vars(test_access.AccessTests):
 if name.startswith('test_') and name not in vars(SecurityTests):setattr(SecurityTests,name,None)

class MigrationSecurityTests(test_access.MigrationTests):
 def test_simultaneous_migration(self):
  self.make_v1();barrier=threading.Barrier(2);results=[]
  from backend.app import migrations
  original=migrations.backup_and_migrate
  def migrate(db,s):barrier.wait(5);return original(db,s)
  def run():
   try:
    with database(self.config,migrate=True) as (db,s):results.append(db.execute('PRAGMA user_version').fetchone()[0])
   except BaseException as e:results.append(type(e).__name__)
  with patch.object(migrations,'backup_and_migrate',migrate):
   ts=[threading.Thread(target=run) for _ in range(2)]
   for t in ts:t.start()
   for t in ts:t.join(10);self.assertFalse(t.is_alive())
  self.assertEqual(results,[6,6])
 def test_disk_restore_and_read(self):
  rid,old=self.make_v1()
  with database(self.config,migrate=True):pass
  backup=next((self.data/'staging/migration-backups').glob('*-schema1.sqlite3'))
  restored=self.data/'restored.sqlite3'
  from contextlib import closing
  with closing(sqlite3.connect(backup)) as src,closing(sqlite3.connect(restored)) as dst:src.backup(dst)
  self.load(database_path=str(restored))
  with database(self.config,migrate=True) as (db,s):
   self.assertEqual(tuple(db.execute('SELECT * FROM revisions').fetchone()),old)
   self.assertEqual(_RevisionStore(db,s).read('p','f',rid)[0].classes,(1,))
 def test_schema2_forward_preserves_rows(self):
  rid,old=self.make_v1()
  with sqlite3.connect(self.data/'db/platform.sqlite3') as db:
   db.executescript((Path(__file__).parents[1]/'backend/app/migration_v2.sql').read_text())
   db.execute('PRAGMA user_version=2')
  with database(self.config,migrate=True) as (db,settings):
   self.assertEqual(tuple(db.execute('SELECT * FROM revisions').fetchone()),old)
   self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0],6)
   self.assertEqual(_RevisionStore(db,settings).read('p','f',rid)[0].classes,(1,))
  self.assertEqual(len(list((self.data/'staging/migration-backups').glob('*-schema2.sqlite3'))),1)
 def test_identity_change_at_lock_boundary(self):
  self.make_v1()
  from backend.app import migrations
  original=migrations.validate;calls=[]
  def validate(db,version):
   calls.append(version)
   if len(calls)==2:db.execute('PRAGMA application_id=123')
   return original(db,version)
  with patch.object(migrations,'validate',validate),self.assertRaises(ValueError):
   with database(self.config,migrate=True):pass
  with sqlite3.connect(self.data/'db/platform.sqlite3') as db:
   self.assertEqual(db.execute('PRAGMA application_id').fetchone()[0],0x41504C54)
   self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0],1)
 def test_concurrent_bootstrap(self):
  self.load()
  with database(self.config):pass
  barrier=threading.Barrier(2);results=[]
  def run():
   try:
    with database(self.config) as (db,s):barrier.wait(5);bootstrap_first_admin(db,'local')
    results.append('ok')
   except ValueError:results.append('denied')
   except BaseException as e:results.append(type(e).__name__)
  ts=[threading.Thread(target=run) for _ in range(2)]
  for t in ts:t.start()
  for t in ts:t.join(8);self.assertFalse(t.is_alive())
  self.assertCountEqual(results,['ok','denied'])
for name in vars(test_access.MigrationTests):
 if name.startswith('test_') and name not in vars(MigrationSecurityTests):setattr(MigrationSecurityTests,name,None)
