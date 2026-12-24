import dataclasses
import sqlite3
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import test_foundation
from backend.app.database import database, APPLICATION_ID
from backend.app.access import Authority, AccessContext, AccessDenied
from backend.app.operations import Operations, bootstrap_first_admin
from backend.app.annotations import _RevisionStore
from backend.app.masks import SemanticMask

class AccessTests(test_foundation.FoundationTests):
 def setUp(self):
  super().setUp();self.load();self.context=database(self.config);self.db,self.settings=self.context.__enter__()
  self.authority=Authority();self.admin_id=bootstrap_first_admin(self.db,'管理者')
  self.admin=self.authority._issue_after_authentication(self.admin_id)
  self.ops=Operations(self.db,self.settings,self.authority)
  self.editor_id=self.ops.create_user(self.admin,'編集者');self.viewer_id=self.ops.create_user(self.admin,'閲覧者')
  self.editor=self.authority._issue_after_authentication(self.editor_id);self.viewer=self.authority._issue_after_authentication(self.viewer_id)
  self.project=self.ops.create_project(self.admin,'研究A');self.other=self.ops.create_project(self.admin,'研究B')
  self.ops.set_member(self.admin,self.project,self.editor_id,'editor');self.ops.set_member(self.admin,self.project,self.viewer_id,'viewer')
  self.sid=self.ops.create_class_set(self.admin,self.project,[dict(value=1,name='葉',color='#00ff00')])
  self.db.execute("INSERT INTO media_versions VALUES(?,'m','image','test')",(self.project,))
  self.db.execute("INSERT INTO frames VALUES(?,'f','m',0,1,1)",(self.project,))
  self.mask=SemanticMask(1,1,(1,),(0,))
 def tearDown(self):
  self.context.__exit__(None,None,None);super().tearDown()
 def save(self,context=None,**kw):
  args=dict(project=self.project,frame='f',class_set=self.sid,mask=self.mask,objects={})
  return self.ops.save(context or self.editor,**(args|kw))
 def test_user_registration_and_immutable_identity(self):
  rev=self.save();self.ops.update_user(self.admin,self.editor_id,display_name='変更後')
  self.assertEqual(self.ops.get_user(self.editor,self.editor_id)['display_name'],'変更後')
  self.assertEqual(self.ops.read(self.editor,self.project,'f',rev)[1]['actor'],self.editor_id)
  self.assertEqual(self.db.execute('SELECT user_id FROM revision_actors WHERE revision_id=?',(rev,)).fetchone()[0],self.editor_id)
 def test_project_creation_separate_permission(self):
  with self.assertRaises(AccessDenied):self.ops.create_project(self.editor,'拒否')
  self.ops.update_user(self.admin,self.editor_id,can_create_projects=True)
  p=self.ops.create_project(self.editor,'許可')
  self.assertEqual(self.ops.members(self.editor,p)[0]['role'],'manager')
  with self.assertRaises(AccessDenied):self.ops.update_project(self.editor,self.project,'拒否','')
 def test_viewer_cannot_save(self):
  with self.assertRaises(AccessDenied):self.save(self.viewer)
 def test_cross_project(self):
  for action in ('view','edit','manage','labels','export','review','approve_reedit'):
   with self.subTest(action=action),self.assertRaises(AccessDenied):self.ops.check(self.editor,self.other,action)
  with self.assertRaises(AccessDenied):self.save(project=self.other)
  with self.assertRaises(AccessDenied):self.ops.get_project(self.viewer,self.other)
 def test_removed_membership_and_old_context(self):
  self.ops.set_member(self.admin,self.project,self.editor_id,None)
  with self.assertRaises(AccessDenied):self.save()
 def test_disabled_user_old_context(self):
  self.ops.update_user(self.admin,self.editor_id,active=False)
  with self.assertRaises(AccessDenied):self.save()
  with self.assertRaises(AccessDenied):self.ops.get_project(self.editor,self.project)
 def test_role_downgrade(self):
  self.ops.set_member(self.admin,self.project,self.editor_id,'viewer')
  with self.assertRaises(AccessDenied):self.save()
 def test_context_forgery_and_actor_keyword(self):
  before=list(self.db.iterdump())
  for ctx in (self.admin_id,AccessContext(self.admin_id,'fake'),dataclasses.replace(self.editor,user_id=self.admin_id),Authority()._issue_after_authentication(self.editor_id)):
   with self.subTest(ctx=type(ctx).__name__),self.assertRaises(AccessDenied):self.save(ctx)
  with self.assertRaises(TypeError):self.save(actor=self.admin_id)
  self.assertEqual(before,list(self.db.iterdump()))
 def test_no_self_promotion_or_registration(self):
  for fn in (lambda:self.ops.update_user(self.editor,self.editor_id,system_admin=True),lambda:self.ops.update_user(self.editor,self.editor_id,can_create_projects=True),lambda:self.ops.create_user(self.viewer,'侵入者')):
   with self.assertRaises(AccessDenied):fn()
 def test_class_sets_manager_only(self):
  definitions=[dict(value=1,name='改名',color='#000000')]
  for ctx in (self.editor,self.viewer):
   with self.assertRaises(AccessDenied):self.ops.create_class_set(ctx,self.project,definitions)
  self.ops.set_member(self.admin,self.project,self.editor_id,'manager')
  new=self.ops.create_class_set(self.editor,self.project,definitions)
  self.assertNotEqual(new,self.sid)
  self.assertEqual(self.db.execute('SELECT name FROM classes WHERE set_id=?',(self.sid,)).fetchone()[0],'葉')
  with self.assertRaises(AccessDenied):self.ops.create_class_set(self.editor,self.other,definitions)
 def test_independent_export_permission(self):
  with self.assertRaises(AccessDenied):self.ops.check(self.viewer,self.project,'export')
  self.ops.set_permission(self.admin,self.project,self.viewer_id,'export',True)
  self.ops.check(self.viewer,self.project,'export')
  with self.assertRaises(AccessDenied):self.save(self.viewer)
  self.ops.set_member(self.admin,self.project,self.viewer_id,None)
  self.assertEqual(self.db.execute('SELECT count(*) FROM project_permissions WHERE user_id=?',(self.viewer_id,)).fetchone()[0],0)
 def test_manager_export_remains_independent(self):
  self.ops.set_member(self.admin,self.project,self.editor_id,'manager')
  with self.assertRaises(AccessDenied):self.ops.check(self.editor,self.project,'export')
  self.ops.set_permission(self.admin,self.project,self.editor_id,'export',True)
  self.ops.check(self.editor,self.project,'export')
  self.ops.set_permission(self.admin,self.project,self.editor_id,'export',False)
  with self.assertRaises(AccessDenied):self.ops.check(self.editor,self.project,'export')
 def test_attribution_mismatch_rejected(self):
  rid=self.save()
  with self.assertRaises(sqlite3.IntegrityError):
   self.db.execute('INSERT OR REPLACE INTO revision_actors VALUES(?,?)',(rid,self.admin_id))
 def test_invalid_roles_and_permissions(self):
  for role in ('admin','owner','invalid'):
   with self.assertRaises(ValueError):self.ops.set_member(self.admin,self.project,self.editor_id,role)
  with self.assertRaises(ValueError):self.ops.set_permission(self.admin,self.project,self.editor_id,'system_admin',True)
  with self.assertRaises(AccessDenied):self.ops.check(self.admin,self.project,'undefined')
  with self.assertRaises(sqlite3.IntegrityError):self.db.execute('UPDATE project_memberships SET role=\'unknown\'')
 def test_protected_data_denies_admin_too(self):
  self.db.execute('INSERT INTO frame_edit_guards VALUES(?,?,1)',(self.project,'f'))
  for ctx in (self.admin,self.editor):
   with self.assertRaises(AccessDenied):self.save(ctx)
 def test_bootstrap_once_and_last_admin(self):
  with self.assertRaises(ValueError):bootstrap_first_admin(self.db,'他')
  with self.assertRaises(ValueError):self.ops.update_user(self.admin,self.admin_id,active=False)
  with self.assertRaises(ValueError):self.ops.set_member(self.admin,self.project,self.admin_id,None)
 def test_denied_does_not_write_blob_or_db(self):
  before=list(self.db.iterdump())
  with patch.object(_RevisionStore,'_put',side_effect=AssertionError('拒否時のファイル書込')):
   with self.assertRaises(AccessDenied):self.save(self.viewer)
  self.assertEqual(before,list(self.db.iterdump()))

for name in list(vars(test_foundation.FoundationTests)):
 if name.startswith('test_') and name not in vars(AccessTests):setattr(AccessTests,name,None)

class MigrationTests(test_foundation.FoundationTests):
 def make_v1(self):
  self.load();path=self.data/'db/platform.sqlite3';path.parent.mkdir()
  db=sqlite3.connect(path,isolation_level=None);db.row_factory=sqlite3.Row;db.execute('PRAGMA foreign_keys=ON')
  sql=(Path(__file__).parents[1]/'backend/app/schema.sql').read_text()
  for table in ('media_versions','frames','class_registry','objects','classes','revisions'):
   for action in ('UPDATE','DELETE'):sql+=f"\nCREATE TRIGGER immutable_{table}_{action} BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'immutable record'); END;"
  db.executescript(sql);db.execute(f'PRAGMA application_id={APPLICATION_ID}');db.execute('PRAGMA user_version=1')
  db.execute("INSERT INTO projects VALUES('p','old')");db.execute("INSERT INTO media_versions VALUES('p','m','image','old')")
  db.execute("INSERT INTO frames VALUES('p','f','m',0,1,1)");db.execute("INSERT INTO class_sets VALUES('p','s',0)")
  db.execute("INSERT INTO class_registry VALUES('p',1,'c')");db.execute("INSERT INTO classes VALUES('p','s',1,'old','#ffffff')")
  db.execute("UPDATE class_sets SET sealed=1")
  settings=self.load();payload=SemanticMask(1,1,(1,),(0,)).encode()
  digest=_RevisionStore(db,settings)._put(payload);rid='legacy-revision'
  db.execute("INSERT INTO revisions VALUES('p','f',?,NULL,'s',?,'{}','legacy actor','{}','old-time')",(rid,digest))
  db.execute("INSERT INTO heads VALUES('p','f',?)",(rid,))
  revision=tuple(db.execute('SELECT * FROM revisions').fetchone());db.close()
  return rid,revision
 def test_explicit_migration_preserves_revisions_and_masks(self):
  rid,old=self.make_v1()
  with self.assertRaises(ValueError):
   with database(self.config):pass
  with database(self.config,migrate=True) as (db,s):
   self.assertEqual(tuple(db.execute('SELECT * FROM revisions').fetchone()),old)
   self.assertEqual(_RevisionStore(db,s).read('p','f',rid)[0],SemanticMask(1,1,(1,),(0,)))
   self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0],6)
   self.assertEqual(db.execute('SELECT count(*) FROM users').fetchone()[0],0)
   with self.assertRaises(sqlite3.IntegrityError):db.execute("UPDATE revisions SET actor='changed'")
  backups=list((self.data/'staging/migration-backups').glob('*.sqlite3'));self.assertEqual(len(backups),1)
  with sqlite3.connect(backups[0]) as saved:self.assertEqual(saved.execute('PRAGMA user_version').fetchone()[0],1)
 def test_unknown_schema_rejected(self):
  self.make_v1()
  with sqlite3.connect(self.data/'db/platform.sqlite3') as db:db.execute('PRAGMA user_version=999')
  with self.assertRaises(ValueError):
   with database(self.config,migrate=True):pass
 def test_migration_failure_rolls_back(self):
  self.make_v1();original=Path.read_text
  def changed(path,*a,**kw):
   s=original(path,*a,**kw)
   return s+'\nCREATE TABLE users(bad TEXT);\n' if path.name=='migration_v2.sql' else s
  with patch.object(Path,'read_text',changed),self.assertRaises(sqlite3.OperationalError):
   with database(self.config,migrate=True):pass
  with sqlite3.connect(self.data/'db/platform.sqlite3') as db:
   self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0],1)
   self.assertEqual(len(db.execute('PRAGMA table_info(projects)').fetchall()),2)
   self.assertEqual(db.execute('SELECT count(*) FROM revisions').fetchone()[0],1)
for name in list(vars(test_foundation.FoundationTests)):
 if name.startswith('test_') and name not in vars(MigrationTests):setattr(MigrationTests,name,None)
