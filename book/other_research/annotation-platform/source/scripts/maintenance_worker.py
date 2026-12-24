"""CPU出力と設定済み別装置への定期バックアップ．GPU・既存環境を使わない．"""
import argparse,sys,time,tomllib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.exports import export_once
from backend.app.backups import create_backup,backup_status
from backend.app.settings import Settings
from backend.app.database import database
from backend.app.transcripts import prepare_next_transcript
import fcntl
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--once',action='store_true');a=p.parse_args();s=Settings.load(a.config)
lock_path=s.data_dir/'staging'/'maintenance.lock';lock_path.parent.mkdir(exist_ok=True);lock=lock_path.open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit('メンテナンスワーカーは既に実行中です．')
interval=tomllib.loads((s.code_dir/'config/maintenance.toml').read_text())['backup_interval_seconds']
if type(interval) is not int or interval<60:raise SystemExit('間隔は60秒以上です．')
next_transcript_scan=0.0
while True:
 try:
  done=export_once(a.config);status=backup_status(s)
  if status['enabled']:
   latest=max(((s.backup_dir/name/'manifest.json').stat().st_mtime for name in status['backups']),default=0)
   if time.time()-latest>=interval:print('backup:',create_backup(a.config),flush=True)
 except Exception as exc:print('maintenance error:',str(exc),file=sys.stderr,flush=True);done=False
 if time.monotonic()>=next_transcript_scan:
  next_transcript_scan=time.monotonic()+3
  try:
   with database(a.config) as (db,settings):
    prepare_next_transcript(db,settings)
  except Exception as exc:
   print('transcript preparation error:',str(exc),file=sys.stderr,flush=True)
 if a.once:break
 if not done:time.sleep(1)
