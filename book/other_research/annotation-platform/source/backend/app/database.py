"""明示初期化専用．Web初期化からは接続しない．"""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from .settings import Settings, safe_path

class TrackedConnection(sqlite3.Connection):
    """SQLite自身のトランザクション命令を追跡（Cursor・executescriptも含む）．"""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.transaction_epoch=0
        self._observer=None
        super().set_trace_callback(self._trace)
    def _trace(self,sql):
        word=sql.strip().split(None,1)[0].upper() if sql.strip() else ''
        if word in ('BEGIN','COMMIT','END','ROLLBACK','SAVEPOINT','RELEASE'):
            self.transaction_epoch+=1
        if self._observer:self._observer(sql)
    def set_trace_callback(self,callback):
        self._observer=callback

APPLICATION_ID = 0x41504C54
SCHEMA_VERSION = 6

@contextmanager
def database(config_path, *, migrate=False):
    settings=Settings.load(Path(config_path))
    path=safe_path(str(settings.database_path))
    for suffix in ('-wal','-shm','-journal'):
        sidecar=Path(str(path)+suffix)
        if sidecar.is_symlink(): raise ValueError('DBサイドカーへのリンクは使用できません．')
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    db=sqlite3.connect(path,timeout=5,isolation_level=None,factory=TrackedConnection,check_same_thread=False)
    db.row_factory=sqlite3.Row
    try:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA recursive_triggers=ON')
        if not db.execute('PRAGMA foreign_keys').fetchone()[0] or not db.execute('PRAGMA recursive_triggers').fetchone()[0]:raise ValueError('必須DB設定が無効です．')
        identity=db.execute('PRAGMA application_id').fetchone()[0]
        version=db.execute('PRAGMA user_version').fetchone()[0]
        tables=db.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        if identity!=APPLICATION_ID and (identity or tables or version):
            raise ValueError('別アプリケーションのDBです．')
        if identity==APPLICATION_ID and version!=SCHEMA_VERSION:
            if version in (1,2,3,4,5) and migrate:
                from .migrations import backup_and_migrate
                backup_and_migrate(db,settings)
            else:
                raise ValueError('未対応または明示移行が必要なDBスキーマ版です．')
        if not identity:
            sql=Path(__file__).with_name('schema.sql').read_text()
            for table in ('media_versions','frames','class_registry','objects','classes','revisions'):
                for action in ('UPDATE','DELETE'):
                    sql+=f"\nCREATE TRIGGER immutable_{table}_{action} BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'immutable record'); END;"
            sql+=Path(__file__).with_name('migration_v2.sql').read_text()
            sql+=Path(__file__).with_name('migration_v3.sql').read_text()
            sql+=Path(__file__).with_name('migration_v4.sql').read_text()
            sql+=Path(__file__).with_name('migration_v5.sql').read_text()
            sql+=Path(__file__).with_name('migration_v6.sql').read_text()
            db.executescript('BEGIN IMMEDIATE;'+sql+f'PRAGMA application_id={APPLICATION_ID};PRAGMA user_version={SCHEMA_VERSION};COMMIT;')
        db.execute('PRAGMA journal_mode=WAL')
        yield db,settings
    finally:
        db.close()
