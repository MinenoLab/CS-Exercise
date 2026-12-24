"""専用SAMの停止/再開．tokenを表示せず，既存8000へは接続しない．"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.settings import Settings
import httpx

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['status','stop','resume']);p.add_argument('--config',type=Path,required=True);a=p.parse_args();settings=Settings.load(a.config)
 token=(settings.data_dir/'models/sam3/service.token').read_text().strip()
 with httpx.Client(base_url='http://127.0.0.1:8002',headers={'Authorization':'Bearer '+token},trust_env=False,timeout=30) as client:
  response=client.get('/health') if a.action=='status' else client.post('/runtime/'+a.action)
  response.raise_for_status();print(json.dumps(response.json(),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
