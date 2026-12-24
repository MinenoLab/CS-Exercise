"""DB接続・推論・ワーカーを起動しない最小アプリケーション．"""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from fastapi import FastAPI
from .settings import Settings, safe_path

def create_app(config_path: Path) -> FastAPI:
    settings = Settings.load(config_path)
    # ファイル書き込みを行う直前にも実体パスを検証する．
    target = safe_path(str(settings.log_path))
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    logger = logging.getLogger('annotation-platform.' + str(target))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = RotatingFileHandler(target, maxBytes=1_000_000, backupCount=2, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
    app = FastAPI(title='汎用アノテーション基盤', docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    @app.get('/health')
    def health():
        return {'app_id':settings.app_id,'status':'ok','stage':'4-1','gpu_enabled':False}
    logger.info('独立開発基盤を初期化しました．GPU・DB接続・推論接続は起動していません．')
    return app
