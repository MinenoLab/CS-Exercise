"""新システムの空スキーマだけを明示初期化する．"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.database import database
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
if __name__=='__main__':
    args=p.parse_args()
    with database(args.config) as (db,settings):
        print('専用DBを初期化しました：',settings.database_path,'スキーマ版',db.execute('PRAGMA user_version').fetchone()[0])
