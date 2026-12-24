"""書き込み前に全設定を検証する．既存環境への既定接続は禁止．"""
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import tomllib
from urllib.parse import urlsplit

class ConfigurationError(ValueError):
    pass

def overlaps(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)

@cache
def protected_dirs(config: Path) -> tuple[Path, ...]:
    try:
        entries = tomllib.loads(config.read_text())['protected_dirs']
        if not isinstance(entries, list) or not all(
            isinstance(entry, str) and Path(entry).is_absolute() for entry in entries
        ):
            raise ValueError
        return tuple(Path(entry).resolve() for entry in entries)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise ConfigurationError('保護対象の設定を読み込めません。config/local.toml を確認してください。') from exc


LOCAL_CONFIG = Path(__file__).resolve().parents[2] / 'config' / 'local.toml'


def safe_path(value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError('絶対パスを設定してください．')
    path = Path(value)
    if not path.is_absolute():
        raise ConfigurationError('相対パスは使用できません．')
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ConfigurationError('実体パスを解決できません．') from exc
    if any(overlaps(resolved, directory) for directory in protected_dirs(LOCAL_CONFIG)):
        raise ConfigurationError('指定したパスは保護対象のディレクトリと重複しています。')
    return resolved

@dataclass(frozen=True)
class Settings:
    app_id: str
    code_dir: Path
    data_dir: Path
    database_path: Path
    log_path: Path
    web_port: int
    inference_url: str | None
    gpu_enabled: bool
    backup_dir: Path | None

    @classmethod
    def load(cls, path: Path):
        try:
            values = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigurationError('設定ファイルを読み込めません．') from exc
        required = {'app_id','code_dir','data_dir','database_path','log_path','web_port','inference_url','gpu_enabled','backup_dir'}
        if set(values) != required:
            raise ConfigurationError('設定項目が不足しているか，不明な項目があります．')
        if values['app_id'] != 'annotation-platform':
            raise ConfigurationError('アプリケーション識別名が違います．')
        code, data = safe_path(values['code_dir']), safe_path(values['data_dir'])
        if not code.is_dir() or not data.is_dir() or overlaps(code, data):
            raise ConfigurationError('コードとデータには独立した既存ディレクトリが必要です．')
        if code != Path(__file__).resolve().parents[2]:
            raise ConfigurationError('設定と実行コードの配置が一致しません．')
        database, log = safe_path(values['database_path']), safe_path(values['log_path'])
        if database == log or not all(p.is_relative_to(data) and p != data for p in (database,log)):
            raise ConfigurationError('DBとログは別ファイルとして専用データ領域内に指定してください．')
        if any(p.exists() and not p.is_file() for p in (database,log)):
            raise ConfigurationError('DB・ログの指定先はファイルでなければなりません．')
        port = values['web_port']
        if type(port) is not int or not 1024 <= port <= 65535 or port in (8080,8000):
            raise ConfigurationError('専用のWebポートが必要です．')
        if type(values['gpu_enabled']) is not bool or values['gpu_enabled']:
            raise ConfigurationError('GPUの利用はAIワーカーの設定で有効にしてください。')
        url = values['inference_url']
        if not isinstance(url,str):
            raise ConfigurationError('推論URLの設定が不正です．')
        if url:
            try:
                parsed = urlsplit(url)
                valid = parsed.scheme in ('http','https') and parsed.hostname and parsed.port not in (8000,8080) and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment
            except ValueError:
                valid = False
            if not valid:
                raise ConfigurationError('推論接続先は専用URLが必要です．')
        backup = safe_path(values['backup_dir']) if values['backup_dir'] else None
        if backup and (overlaps(backup,code) or overlaps(backup,data)):
            raise ConfigurationError('バックアップ先をコード・データ領域から分離してください．')
        return cls(values['app_id'],code,data,database,log,port,url or None,False,backup)

    def require_backup(self):
        if self.backup_dir is None:
            raise ConfigurationError('バックアップ先が未設定です．実行できません．')
        return self.backup_dir
