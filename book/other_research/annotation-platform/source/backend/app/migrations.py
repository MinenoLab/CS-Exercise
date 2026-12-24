"""明示前方移行．ディスク復元確認とロック後の対象再検証．"""
import os
from contextlib import closing
from pathlib import Path
import sqlite3
import uuid
from .settings import safe_path

APP_ID=0x41504C54
LATEST=6

def base_sql():
    sql=Path(__file__).with_name('schema.sql').read_text()
    for table in ('media_versions','frames','class_registry','objects','classes','revisions'):
        for action in ('UPDATE','DELETE'):
            sql+=f"\nCREATE TRIGGER immutable_{table}_{action} BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'immutable record'); END;"
    return sql

def schema_signature(db):
    return list(map(tuple,db.execute("SELECT type,name,tbl_name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name")))

def validate(db,version):
    if db.execute('PRAGMA application_id').fetchone()[0]!=APP_ID or version not in (1,2,3,4,5,6) or db.execute('PRAGMA user_version').fetchone()[0]!=version:
        raise ValueError('対象DBの識別情報または版が不正です．')
    with closing(sqlite3.connect(':memory:')) as expected:
        expected.executescript(base_sql())
        for v in range(2,version+1):expected.executescript(Path(__file__).with_name(f'migration_v{v}.sql').read_text())
        if schema_signature(db)!=schema_signature(expected):raise ValueError('既知のスキーマと一致しません．')

def fingerprint(db):
    import hashlib
    h=hashlib.sha256()
    for row in db.iterdump():h.update(row.encode());h.update(b'\x00')
    return (db.execute('PRAGMA application_id').fetchone()[0],db.execute('PRAGMA user_version').fetchone()[0],h.hexdigest())

def execute_statements(db,sql):
    statement=''
    for line in sql.splitlines(True):
        statement+=line
        if sqlite3.complete_statement(statement):db.execute(statement);statement=''
    if statement.strip():raise ValueError('不完全な移行SQLです．')

def backup_and_migrate(db,settings):
    actual=Path(db.execute('PRAGMA database_list').fetchone()[2]).resolve()
    if actual!=settings.database_path:raise ValueError('移行対象が設定と違います．')
    identity=(actual.stat().st_dev,actual.stat().st_ino)
    db.execute('BEGIN')
    try:
        version=db.execute('PRAGMA user_version').fetchone()[0]
        validate(db,version)
    except BaseException:
        db.execute('ROLLBACK');raise
    if version==LATEST:
        db.execute('ROLLBACK');return None
    folder=safe_path(str(settings.data_dir/'staging'/'migration-backups'))
    if not folder.is_relative_to(settings.data_dir):raise ValueError('退避先が領域外です．')
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    dest=folder/(uuid.uuid4().hex+f'-schema{version}.sqlite3')
    fd=os.open(dest,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    restore=dest.with_suffix('.restore-check.sqlite3')
    try:
        with closing(sqlite3.connect(dest)) as backup:
            db.backup(backup)
            with closing(sqlite3.connect(restore)) as restored:
                backup.backup(restored)
        with closing(sqlite3.connect(f'file:{restore}?mode=ro',uri=True)) as restored, closing(sqlite3.connect(f'file:{dest}?mode=ro',uri=True)) as backup:
            for connection in (restored,backup):
                if connection.execute('PRAGMA integrity_check').fetchone()[0]!='ok' or connection.execute('PRAGMA foreign_key_check').fetchall():raise ValueError('退避・復元検証に失敗しました．')
            if fingerprint(backup)!=fingerprint(restored):raise ValueError('復元内容が一致しません．')
            saved=fingerprint(backup)
    finally:
        restore.unlink(missing_ok=True)
        if db.in_transaction:db.execute('ROLLBACK')
    db.execute('BEGIN IMMEDIATE')
    try:
        if (actual.stat().st_dev,actual.stat().st_ino)!=identity or Path(db.execute('PRAGMA database_list').fetchone()[2]).resolve()!=actual:raise ValueError('移行対象ファイルが変更されました．')
        current=db.execute('PRAGMA user_version').fetchone()[0]
        validate(db,current)
        if current==LATEST:
            db.execute('COMMIT');return dest
        if current!=version or fingerprint(db)!=saved:raise ValueError('退避後にDBが変更されました．再実行してください．')
        for v in range(current+1,LATEST+1):
            execute_statements(db,Path(__file__).with_name(f'migration_v{v}.sql').read_text())
            db.execute(f'PRAGMA user_version={v}')
        validate(db,LATEST)
        if db.execute('PRAGMA foreign_key_check').fetchall():raise ValueError('外部キー検査に失敗しました．')
        db.execute('COMMIT')
    except BaseException:
        if db.in_transaction:db.execute('ROLLBACK')
        raise
    return dest
