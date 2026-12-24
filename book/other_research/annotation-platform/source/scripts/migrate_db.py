"""設定で指定した専用データベースを移行する。"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.database import database
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);args=p.parse_args()
 with database(args.config,migrate=True) as (db,settings):
  print('専用DBスキーマ版:',db.execute('PRAGMA user_version').fetchone()[0])
