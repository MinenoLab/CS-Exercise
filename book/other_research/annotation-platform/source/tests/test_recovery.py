import subprocess,sys,socket
from pathlib import Path
import test_ai
from backend.app.database import database
from backend.app.recovery import identity,recover_ai
from backend.app.operations import transaction
class RecoveryTests(test_ai.AITests):
 def test_live_unknown_and_dead_worker(self):
  jid=self.job();child=subprocess.Popen([sys.executable,'-u','-c','import signal;print("ready",flush=True);signal.pause()'],stdout=subprocess.PIPE,text=True)
  try:
   self.assertEqual(child.stdout.readline().strip(),'ready')
   boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
   with database(self.config) as (db,s):
    db.execute('INSERT INTO worker_owners VALUES(?,?,?,?,?)',('old',child.pid,boot,ticks,socket.gethostname()));db.execute("UPDATE ai_jobs SET state='running',worker_token='old' WHERE id=?",(jid,))
    with transaction(db):recover_ai(db)
    self.assertEqual(db.execute('SELECT state FROM ai_jobs WHERE id=?',(jid,)).fetchone()[0],'running')
   child.kill();child.wait(5)
   with database(self.config) as (db,s):
    with transaction(db):recover_ai(db)
    row=db.execute('SELECT * FROM ai_jobs WHERE id=?',(jid,)).fetchone();self.assertEqual(row['state'],'failed');self.assertIsNone(row['worker_token'])
    self.assertEqual(db.execute("UPDATE ai_jobs SET state='completed' WHERE id=? AND worker_token='old'",(jid,)).rowcount,0)
  finally:
   if child.poll() is None:child.kill();child.wait(5)
   child.stdout.close()
 def test_unknown_worker_and_sam_stay_blocked(self):
  jid=self.job()
  with database(self.config) as (db,s):
   db.execute("UPDATE ai_jobs SET state='cancel_requested',worker_token='unknown' WHERE id=?",(jid,))
   with transaction(db):recover_ai(db)
   self.assertEqual(db.execute('SELECT state FROM ai_jobs WHERE id=?',(jid,)).fetchone()[0],'cancel_requested')
for name in vars(test_ai.AITests):
 if name.startswith('test_') and name not in vars(RecoveryTests):setattr(RecoveryTests,name,None)
