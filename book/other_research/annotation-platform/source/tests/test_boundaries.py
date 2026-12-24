import test_access
from backend.app.access import _write_grant,AccessDenied
from backend.app.annotations import _RevisionStore
from backend.app.operations import transaction
from backend.app.masks import SemanticMask
class BoundaryTests(test_access.AccessTests):
 def test_transaction_rollover(self):
  repo=_RevisionStore(self.db,self.settings);prepared=repo.prepare(self.mask,{})
  self.db.execute('BEGIN IMMEDIATE')
  with _write_grant(self.db,self.authority,self.editor,self.project,'f') as token:
   self.db.cursor().execute('ROLLBACK')
   with transaction(self.db),self.assertRaises(AccessDenied):repo.save(self.project,'f',self.sid,self.mask,{},token,prepared=prepared)
  self.assertEqual(self.db.execute('SELECT count(*) FROM heads').fetchone()[0],0)
 def test_commit_and_permission_revocation(self):
  repo=_RevisionStore(self.db,self.settings);prepared=repo.prepare(self.mask,{})
  self.db.execute('BEGIN IMMEDIATE')
  with _write_grant(self.db,self.authority,self.editor,self.project,'f') as token:
   self.db.commit()
   self.ops.set_member(self.admin,self.project,self.editor_id,None)
   with transaction(self.db),self.assertRaises(AccessDenied):repo.save(self.project,'f',self.sid,self.mask,{},token,prepared=prepared)
  self.assertEqual(self.db.execute('SELECT count(*) FROM heads').fetchone()[0],0)
 def test_prepared_mismatch(self):
  repo=_RevisionStore(self.db,self.settings);prepared=repo.prepare(self.mask,{})
  with transaction(self.db):
   with _write_grant(self.db,self.authority,self.editor,self.project,'f') as token:
    with self.assertRaises(ValueError):repo.save(self.project,'f',self.sid,SemanticMask(1,1,(0,),(0,)),{},token,prepared=prepared)
  self.assertEqual(self.db.execute('SELECT count(*) FROM revisions').fetchone()[0],0)
for name in vars(test_access.AccessTests):
 if name.startswith('test_') and name not in vars(BoundaryTests):setattr(BoundaryTests,name,None)
