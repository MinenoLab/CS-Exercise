"""ローカル管理者向け：独立領域へ復元して検証．稼働DBは変更しない．"""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.database import database
from backend.app.access import Authority,require_system
from backend.app.backups import restore_bundle
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--admin-id',required=True);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--target',type=Path,required=True);p.add_argument('--confirm-local-restore',action='store_true',required=True);a=p.parse_args()
with database(a.config) as (db,s):
 authority=Authority();require_system(db,authority,authority._issue_after_authentication(a.admin_id))
print(restore_bundle(a.config,a.bundle,a.target))
print('復元領域を検証しました．稼働中DBへの切り替えは行っていません．')
