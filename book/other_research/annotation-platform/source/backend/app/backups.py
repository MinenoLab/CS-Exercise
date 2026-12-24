"""DBスナップショット＋参照ファイルの検証済みバックアップ．稼働DBは上書きしない．"""
import hashlib,json,os,shutil,sqlite3,tempfile,time,uuid
from pathlib import Path
from contextlib import closing
from .settings import safe_path,overlaps,Settings
from .media import inside
from .database import APPLICATION_ID,SCHEMA_VERSION
from .migrations import validate
from .masks import SemanticMask

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while data:=f.read(1024*1024):h.update(data)
    return h.hexdigest()

def references(db):
    files={}
    for row in db.execute('SELECT m.source_key,c.sha256 FROM media_versions m JOIN media_catalog c ON c.project_id=m.project_id AND c.media_id=m.id'):files[row['source_key']]=row['sha256']
    for row in db.execute('SELECT mask_hash FROM revisions UNION SELECT mask_hash FROM ai_candidates'):
        h=row[0];files['annotations/'+h[:2]+'/'+h+'.apsm']=h
    for row in db.execute("SELECT artifact FROM export_jobs WHERE state='completed'"):
        if row[0]:files[row[0]]=None
    return files

def check_db(db):
    if db.execute('PRAGMA application_id').fetchone()[0]!=APPLICATION_ID or db.execute('PRAGMA user_version').fetchone()[0]!=SCHEMA_VERSION:raise ValueError('未対応のバックアップDBです．')
    validate(db,SCHEMA_VERSION)
    check_approved(db)
    if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok' or db.execute('PRAGMA foreign_key_check').fetchall():raise ValueError('DB整合性検査に失敗しました．')

def check_approved(db):
    for version in db.execute('SELECT * FROM approved_versions'):
        target=db.execute('SELECT * FROM review_sets WHERE id=?',(version['set_id'],)).fetchone()
        rows=json.loads(version['snapshot'])
        if not target or target['project_id']!=version['project_id'] or target['media_id']!=version['media_id'] or sorted(r['frame_index'] for r in rows)!=json.loads(target['targets']):raise ValueError('確認済み版の対象集合が不整合です．')
        for row in rows:
            record=db.execute('SELECT * FROM frame_reviews WHERE id=?',(row['id'],)).fetchone()
            revision=db.execute('SELECT * FROM revisions WHERE id=?',(row['revision_id'],)).fetchone()
            if not record or dict(record)!=row or row['set_id']!=target['id'] or row['class_set']!=target['class_set'] or not revision or revision['project_id']!=target['project_id'] or revision['frame_id']!=target['media_id']+':'+str(row['frame_index']) or revision['class_set']!=target['class_set']:raise ValueError('確認済み版を再現できません．')

def verify_bundle(folder):
    folder=safe_path(str(folder));manifest=json.loads((folder/'manifest.json').read_text())
    if manifest.get('complete') is not True:raise ValueError('不完全なバックアップです．')
    for name,h in manifest['files'].items():
        path=inside(folder,name)
        if not path.is_file() or digest(path)!=h:raise ValueError('バックアップファイルが欠落または破損しています．')
    if 'database.sqlite3' not in manifest['files']:raise ValueError('DBがありません．')
    for suffix in ('-wal','-journal'):
        sidecar=folder/('database.sqlite3'+suffix)
        if sidecar.exists() and sidecar.stat().st_size:raise ValueError('バックアップDBは単独ファイルである必要があります．')
    with closing(sqlite3.connect(f'file:{folder}/database.sqlite3?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row;db.execute('PRAGMA foreign_keys=ON');check_db(db)
        for name,h in references(db).items():
            target=inside(folder,'files',name)
            if not target.is_file() or ('files/'+name not in manifest['files']) or (h and digest(target)!=h):raise ValueError('DBの参照ファイルが一致しません．')
            if name.endswith('.apsm'):SemanticMask.decode(target.read_bytes())
    return manifest

def create_backup(config,*,allow_same_device=False):
    from .database import database
    settings=Settings.load(Path(config));root=settings.require_backup();root.mkdir(parents=True,exist_ok=True,mode=0o700)
    if not allow_same_device and root.stat().st_dev==settings.data_dir.stat().st_dev:raise ValueError('同一装置です．本番定期バックアップは別装置へ設定してください．')
    identifier=time.strftime('%Y%m%d-%H%M%S',time.gmtime())+'-'+uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix='.partial-',dir=root) as tmp:
        stage=Path(tmp);(stage/'files').mkdir();snapshot=stage/'database.sqlite3'
        with database(config) as (source,s),closing(sqlite3.connect(snapshot)) as backup:source.backup(backup)
        with closing(sqlite3.connect(snapshot)) as db:
            db.row_factory=sqlite3.Row;db.execute('PRAGMA journal_mode=DELETE');check_db(db);files=references(db)
        # 既存設計は不変媒体・不変マスクを削除しない．DB参照集合はここで固定．
        for path in (settings.data_dir/'derived').rglob('*'):
            if path.is_file() and not any(part.startswith('.') for part in path.relative_to(settings.data_dir).parts):files[str(path.relative_to(settings.data_dir))]=None
        for name,expected in files.items():
            src=inside(settings.data_dir,name);dst=inside(stage,'files',name);dst.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            shutil.copyfile(src,dst);os.chmod(dst,0o600)
            if expected and digest(dst)!=expected:raise ValueError('参照ファイルのハッシュ検証に失敗しました．')
        configs=stage/'config';configs.mkdir()
        shutil.copyfile(config,configs/'application.toml')
        for name in ('web.toml','ai.toml','maintenance.toml'):
            path=settings.code_dir/'config'/name
            if path.is_file():shutil.copyfile(path,configs/name)
        checks={str(f.relative_to(stage)):digest(f) for f in stage.rglob('*') if f.is_file()}
        (stage/'manifest.json').write_text(json.dumps(dict(complete=True,schema=SCHEMA_VERSION,files=checks,created=time.time(),same_device=root.stat().st_dev==settings.data_dir.stat().st_dev),indent=2));verify_bundle(stage)
        # 内容を同期してから成功名へ原子的に切り替える．
        for file in stage.rglob('*'):
            if file.is_file():
                with file.open('rb') as f:os.fsync(f.fileno())
        for directory in sorted([stage]+[p for p in stage.rglob('*') if p.is_dir()],key=lambda p:len(p.parts),reverse=True):
            fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        dest=root/identifier;os.rename(stage,dest)
        fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        return dest

def restore_bundle(config,bundle,target):
    s=Settings.load(Path(config));root=s.require_backup();bundle=inside(root,str(Path(bundle).resolve().relative_to(root)))
    target=safe_path(str(target))
    if target.exists() or overlaps(target,s.code_dir) or overlaps(target,s.data_dir) or overlaps(target,root):raise ValueError('空の独立した復元先を指定してください．')
    verify_bundle(bundle);target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.restore-',dir=target.parent) as temp:
        stage=Path(temp);shutil.copytree(bundle/'files',stage/'data');shutil.copytree(bundle/'config',stage/'config')
        dbpath=stage/'data'/'database'/'platform.sqlite3';dbpath.parent.mkdir(parents=True,exist_ok=True)
        with closing(sqlite3.connect(f'file:{bundle}/database.sqlite3?mode=ro',uri=True)) as src,closing(sqlite3.connect(dbpath)) as db:
            src.backup(db);db.row_factory=sqlite3.Row;db.execute('PRAGMA foreign_keys=ON');check_db(db)
            for name,h in references(db).items():
                file=inside(stage/'data',name)
                if not file.is_file() or (h and digest(file)!=h):raise ValueError('復元後参照検証に失敗しました．')
            # 復元で古い認証や処理を復活させない．履歴と承認版は保持する．
            db.execute('DELETE FROM sessions');db.execute('DELETE FROM edit_presence');db.execute("UPDATE ai_jobs SET state='failed',worker_token=NULL,error='復元により実行状態を失効' WHERE state IN ('running','cancel_requested')");db.execute("UPDATE export_jobs SET state='failed',error='復元により実行状態を失効' WHERE state='running'");db.commit();check_db(db)
        values=dict(app_id=s.app_id,code_dir=str(s.code_dir),data_dir=str(target/'data'),database_path=str(target/'data/database/platform.sqlite3'),log_path=str(target/'data/logs/restored.log'),web_port=s.web_port,inference_url='',gpu_enabled=False,backup_dir='')
        (stage/'restored.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in values.items())+'\n');os.rename(stage,target)
    return target

def backup_status(settings):
    if settings.backup_dir is None:return dict(enabled=False,reason='保存先が未設定です．本番定期バックアップは無効です．',backups=[])
    root=settings.backup_dir
    if not root.exists():return dict(enabled=False,reason='保存先が存在しません．',backups=[])
    enabled=root.stat().st_dev!=settings.data_dir.stat().st_dev
    return dict(enabled=enabled,reason='別ファイルシステムを確認しました．物理装置の独立性は管理者が確認してください．' if enabled else '同一装置のため本番定期バックアップは無効です．',backups=[p.name for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith('.') and (p/'manifest.json').is_file()])
