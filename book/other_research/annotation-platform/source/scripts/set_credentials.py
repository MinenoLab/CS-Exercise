"""既存の初期管理者へローカル端末から認証情報を設定する．"""
import argparse,getpass,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.database import database
from backend.app.auth import username,password_hash,audit
from backend.app.operations import transaction
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--user-id',required=True);p.add_argument('--username',required=True);args=p.parse_args()
password=getpass.getpass('パスワード（12文字以上）: ')
if password!=getpass.getpass('確認: '):raise SystemExit('一致しません．')
name=username(args.username);hashed=password_hash(password)
with database(args.config) as (db,s):
 with transaction(db):
  if not db.execute('SELECT 1 FROM users WHERE id=? AND active=1',(args.user_id,)).fetchone():raise SystemExit('有効な利用者がありません．')
  db.execute('INSERT INTO credentials VALUES(?,?,?) ON CONFLICT(user_id) DO UPDATE SET username=excluded.username,password_hash=excluded.password_hash',(args.user_id,name,hashed))
  audit(db,args.user_id,'local_credentials')
print('認証情報を設定しました．')
