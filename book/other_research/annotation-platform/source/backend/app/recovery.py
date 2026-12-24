"""PIDだけでなく同じホスト・boot・起動tickでワーカーの死を確認する．"""
import os,socket,time
from pathlib import Path

def identity():return (os.getpid(),Path('/proc/sys/kernel/random/boot_id').read_text().strip(),Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],socket.gethostname())
def dead(row):
    if not row or row['host']!=socket.gethostname():return False
    if row['boot_id']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip():return True
    try:return Path(f"/proc/{row['pid']}/stat").read_text().rsplit(')',1)[1].split()[19]!=row['start_ticks']
    except FileNotFoundError:return True
    except (OSError,IndexError):return False

def recover_ai(db):
    for job in db.execute("SELECT * FROM ai_jobs WHERE state IN ('running','cancel_requested')").fetchall():
        owner=db.execute('SELECT * FROM worker_owners WHERE token=?',(job['worker_token'],)).fetchone()
        if not owner or owner['host']!=socket.gethostname():
            db.execute('UPDATE ai_jobs SET error=? WHERE id=?',('ワーカーの生死を確認できません．自動再実行を保留しています．',job['id']));continue
        if dead(owner) and job['model']=='sam3':
            db.execute('UPDATE ai_jobs SET error=? WHERE id=?',('ワーカーは終了しましたがGPUサービスの停止・タスク終了を未確認のため自動復旧しません．',job['id']));continue
        if dead(owner):db.execute('UPDATE ai_jobs SET state=?,worker_token=NULL,error=?,finished=? WHERE id=?',('cancelled' if job['state']=='cancel_requested' else 'failed','ワーカー終了を確認しました．新しいジョブを明示的に投入してください．',time.time(),job['id']))

def recover_exports(db):
    for job in db.execute("SELECT id FROM export_jobs WHERE state='running'").fetchall():
        owner=db.execute('SELECT * FROM worker_owners WHERE token=?',('export:'+job['id'],)).fetchone()
        if dead(owner):db.execute("UPDATE export_jobs SET state='failed',error='出力ワーカー終了を確認しました．再投入してください．',finished=? WHERE id=?",(time.time(),job['id']))
