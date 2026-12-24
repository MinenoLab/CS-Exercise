import io,json,sqlite3,zipfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import test_reviews
from backend.app.database import database
from backend.app.exports import request_export,export_once,polygonize
from backend.app.backups import create_backup,restore_bundle,verify_bundle
from backend.app.access import AccessDenied
from backend.app.masks import SemanticMask
class DeliveryTests(test_reviews.ReviewTests):
 def package(self,fmt='png',lossy=False):
  vid=self.confirmed()
  with database(self.config) as (db,s):jid=request_export(db,self.a,self.ctx,self.pid,[vid],fmt,lossy)
  self.assertTrue(export_once(self.config))
  with database(self.config) as (db,s):return dict(db.execute('SELECT * FROM export_jobs WHERE id=?',(jid,)).fetchone()),s
 def test_png_yolo_coco(self):
  vid=self.confirmed()
  for fmt in ('png','yolo','coco','xany'):
   with database(self.config) as (db,s):jid=request_export(db,self.a,self.ctx,self.pid,[vid],fmt)
   export_once(self.config)
   with database(self.config) as (db,s):job=db.execute('SELECT * FROM export_jobs WHERE id=?',(jid,)).fetchone();self.assertEqual(job['state'],'completed',job['error'])
   with zipfile.ZipFile(s.data_dir/job['artifact']) as z:
    report=json.loads(z.read('conversion_report.json'));self.assertEqual(report['count'],1)
    file=next(n for n in z.namelist() if n.startswith('masks/'));self.assertEqual(tuple(Image.open(io.BytesIO(z.read(file))).get_flattened_data()),(1,)*12)
    self.assertIn('split_group',json.loads(z.read('manifest.json'))[0])
    if fmt=='coco':self.assertTrue(all(c['isthing']==0 for c in json.loads(z.read('panoptic.json'))['categories']))
 def test_png_high_ids_ignore_and_undecided_rejection(self):
  from backend.app.exports import png16
  mask=SemanticMask(3,1,(0,301,65535),(0,0,0));path=self.base/'ids.png';png16(path,mask)
  with Image.open(path) as im:self.assertEqual(tuple(im.get_flattened_data()),(0,301,65535))
  self.setup_review(undecided=True)
  with database(self.config) as (db,s):
   from backend.app.reviews import record
   with self.assertRaises(ValueError):record(db,s,self.a,self.ctx,self.pid,self.mid,0,self.rid,True)
 def test_polygon_loss_detected(self):
  values=[1]*25;values[12]=0
  _,diff=polygonize(SemanticMask(5,5,tuple(values),(0,)*25),{1:'対象'})
  self.assertGreater(diff['1'],0)
 def test_export_refuses_unapproved_and_permission(self):
  with database(self.config) as (db,s):
   with self.assertRaises(ValueError):request_export(db,self.a,self.ctx,self.pid,['missing'],'png')
  vid=self.confirmed()
  with database(self.config) as (db,s):
   with self.assertRaises(AccessDenied):request_export(db,self.a,self.a._issue_after_authentication(self.eid),self.pid,[vid],'png')
 def test_export_failure_not_success(self):
  vid=self.confirmed()
  with database(self.config) as (db,s):jid=request_export(db,self.a,self.ctx,self.pid,[vid],'png')
  with patch('backend.app.exports.png16',side_effect=OSError('disk full')):export_once(self.config)
  with database(self.config) as (db,s):
   job=db.execute('SELECT * FROM export_jobs WHERE id=?',(jid,)).fetchone();self.assertEqual(job['state'],'failed');self.assertIsNone(job['artifact'])
 def backup_config(self):
  self.values['backup_dir']=str(self.base/'backup');self.load()
 def test_backup_restore_roundtrip(self):
  vid=self.confirmed();self.backup_config();bundle=create_backup(self.config,allow_same_device=True);verify_bundle(bundle)
  restored=restore_bundle(self.config,bundle,self.base/'restored')
  with database(restored/'restored.toml') as (db,s):
   self.assertEqual(db.execute('SELECT id FROM approved_versions').fetchone()[0],vid)
   jid=request_export(db,self.a,self.ctx,self.pid,[vid],'png')
  export_once(restored/'restored.toml')
  with database(restored/'restored.toml') as (db,s):self.assertEqual(db.execute('SELECT state FROM export_jobs WHERE id=?',(jid,)).fetchone()[0],'completed')
 def test_backup_disabled_and_incomplete(self):
  with self.assertRaises(ValueError):create_backup(self.config)
  self.backup_config()
  with self.assertRaises(ValueError):create_backup(self.config)
  bundle=create_backup(self.config,allow_same_device=True);(bundle/'database.sqlite3').write_bytes(b'broken')
  with self.assertRaises(ValueError):verify_bundle(bundle)
  self.assertFalse((self.base/'restore').exists())
 def test_backup_missing_blob(self):
  self.confirmed();self.backup_config()
  with database(self.config) as (db,s):
   h=db.execute('SELECT mask_hash FROM revisions').fetchone()[0];(s.data_dir/'annotations'/h[:2]/(h+'.apsm')).unlink()
  with self.assertRaises(FileNotFoundError):create_backup(self.config,allow_same_device=True)
  self.assertEqual(list((self.base/'backup').iterdir()),[])
for name in vars(test_reviews.ReviewTests):
 if name.startswith('test_') and name not in vars(DeliveryTests):setattr(DeliveryTests,name,None)
