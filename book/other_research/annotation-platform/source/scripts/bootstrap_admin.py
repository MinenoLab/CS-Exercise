"""サーバーのファイル権限を持つ管理者専用．認証やセッションは作らない．"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.database import database
from backend.app.operations import bootstrap_first_admin
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--display-name',required=True)
 p.add_argument('--confirm-local-bootstrap',action='store_true',required=True)
 args=p.parse_args()
 with database(args.config) as (db,settings):print('初期管理者ID:',bootstrap_first_admin(db,args.display_name))
