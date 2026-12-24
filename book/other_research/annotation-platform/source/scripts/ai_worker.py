"""Webと独立した逐次ワーカー．既定はGPUを使わない模擬推論．"""
import argparse,sys,time,tomllib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.ai import run_once
from backend.app.adapters import MockAdapter,Sam3LocalAdapter
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--once',action='store_true');p.add_argument('--model',choices=['mock','sam3'],default='mock');p.add_argument('--sam-url',default='');p.add_argument('--gpu-allocation-approved',action='store_true');a=p.parse_args()
if a.model=='sam3':
 from backend.app.settings import Settings
 settings=Settings.load(a.config);options=tomllib.loads((settings.code_dir/'config/ai.toml').read_text())
 if not options['gpu_enabled'] or not options['allocation'].strip():raise SystemExit('GPUは無効または割当未設定です．')
 adapter=Sam3LocalAdapter(a.sam_url or options['sam_url'],a.gpu_allocation_approved,settings.data_dir/'models/sam3/service.token')
else:adapter=MockAdapter()
while True:
 done=run_once(a.config,adapter)
 if a.once:break
 if not done:time.sleep(.5)
