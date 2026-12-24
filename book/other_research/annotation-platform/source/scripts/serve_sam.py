"""新システム専用SAMサービス．既存8000は使用しない．"""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.sam_service import create_sam_service
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args()
import uvicorn
uvicorn.run(create_sam_service(a.config),host='127.0.0.1',port=8002,proxy_headers=False)
