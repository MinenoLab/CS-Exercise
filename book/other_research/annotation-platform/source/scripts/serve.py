"""専用設定を明示して開発サーバーを起動する．"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.web import create_web_app

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--web-config', type=Path, help='Web設定のパス（既定はconfig/web.toml）')
    parser.add_argument('--trusted-proxy',default='',help='信頼するプロキシIPだけを明示（通常は未指定）')
    args=parser.parse_args()
    app=create_web_app(args.config, args.web_config)
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=app.state.settings.web_port,proxy_headers=bool(args.trusted_proxy),forwarded_allow_ips=args.trusted_proxy)
if __name__=='__main__':
    main()
