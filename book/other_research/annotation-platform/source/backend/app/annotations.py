"""画素ペアの不変保存とフレーム単位の楽観的競合検出．API・権限は次段階．"""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid
from .masks import SemanticMask
from .settings import safe_path

class ConflictError(ValueError): pass

@dataclass(frozen=True)
class PreparedMask:
    mask: SemanticMask
    objects: tuple
    digest: str
    meta: str

class _RevisionStore:
    def __init__(self,db,settings):
        self.db,self.settings=db,settings

    def blob_path(self,digest):
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest): raise ValueError('不正なハッシュです．')
        p=safe_path(str(self.settings.data_dir/'annotations'/digest[:2]/(digest+'.apsm')))
        if not p.is_relative_to(self.settings.data_dir): raise ValueError('保存先がデータ領域外です．')
        return p

    def _put(self,payload):
        digest=hashlib.sha256(payload).hexdigest();dest=self.blob_path(digest)
        dest.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        if dest.exists():
            if dest.read_bytes()!=payload:raise ValueError('既存マスクの破損を検出しました．')
            return digest
        fd,name=tempfile.mkstemp(prefix='.mask-',dir=dest.parent)
        try:
            with os.fdopen(fd,'wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
            try:os.link(name,dest)
            except FileExistsError:
                if dest.read_bytes()!=payload:raise ValueError('既存マスクの破損を検出しました．')
            directory=os.open(dest.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(directory)
            finally:os.close(directory)
        finally:Path(name).unlink(missing_ok=True)
        return digest

    def prepare(self,mask,objects,provenance=None):
        if not isinstance(mask,SemanticMask):raise ValueError('対応するマスク形式が必要です．')
        if not isinstance(objects,dict) or any(type(k) is not int or not 1<=k<=4294967295 or type(v) is not int for k,v in objects.items()):
            raise ValueError('個体定義が不正です．')
        if provenance is not None and not isinstance(provenance,dict):raise ValueError('生成情報はオブジェクト形式が必要です．')
        meta=json.dumps(provenance if provenance is not None else {},ensure_ascii=False,allow_nan=False)
        return PreparedMask(mask,tuple(sorted(objects.items())),self._put(mask.encode()),meta)

    def save(self,project,frame,class_set,mask,objects,grant,expected_revision=None,provenance=None,*,prepared=None):
        from .access import _consume_write_grant
        actor=_consume_write_grant(grant,self.db,project,frame)
        if prepared is None:raise ValueError('事前準備したマスクが必要です．')
        if not isinstance(prepared,PreparedMask) or prepared.mask!=mask or prepared.objects!=tuple(sorted(objects.items())):
            raise ValueError('準備済みマスクと保存対象が一致しません．')
        if prepared.meta!=json.dumps(provenance if provenance is not None else {},ensure_ascii=False,allow_nan=False):raise ValueError('準備済み生成情報が一致しません．')
        digest,meta=prepared.digest,prepared.meta
        # 変更可能なobjectsは準備後に再検証する．
        if not isinstance(objects,dict) or any(type(k) is not int or type(v) is not int for k,v in objects.items()):raise ValueError('対象定義が不正です．')
        current=self.db.execute('SELECT revision_id FROM heads WHERE project_id=? AND frame_id=?',(project,frame)).fetchone()
        current=current[0] if current else None
        if current!=expected_revision:raise ConflictError('他の保存があるため，再読み込みが必要です．')
        info=self.db.execute('SELECT width,height,media_id FROM frames WHERE project_id=? AND id=?',(project,frame)).fetchone()
        if not info or tuple(info)[:2]!=(mask.width,mask.height):raise ValueError('フレームまたは寸法が一致しません．')
        sealed=self.db.execute('SELECT sealed FROM class_sets WHERE project_id=? AND id=?',(project,class_set)).fetchone()
        if not sealed or not sealed[0]:raise ValueError('確定したクラス定義版が必要です．')
        classes={r[0] for r in self.db.execute('SELECT value FROM classes WHERE project_id=? AND set_id=?',(project,class_set))}
        if any(v not in classes for v in objects.values()):raise ValueError('対象のクラスが未定義です．')
        registered={r[0]:r[1] for r in self.db.execute('SELECT id,class_value FROM objects WHERE project_id=? AND media_id=?',(project,info['media_id']))}
        if any(registered.get(k)!=v for k,v in objects.items()):raise ValueError('個体の定義と媒体が一致しません．')
        mask.validate_catalog(classes,objects)
        revision=uuid.uuid4().hex
        self.db.execute('INSERT INTO revisions VALUES(?,?,?,?,?,?,?,?,?,?)',(project,frame,revision,current,class_set,digest,json.dumps(objects,sort_keys=True),actor,meta,datetime.now(timezone.utc).isoformat()))
        self.db.execute('INSERT INTO heads VALUES(?,?,?) ON CONFLICT(project_id,frame_id) DO UPDATE SET revision_id=excluded.revision_id',(project,frame,revision))
        self.db.execute('INSERT INTO revision_actors VALUES(?,?)',(revision,actor))
        return revision

    def read(self,project,frame,revision):
        row=self.db.execute('SELECT * FROM revisions WHERE project_id=? AND frame_id=? AND id=?',(project,frame,revision)).fetchone()
        if not row:raise KeyError('対象の版がありません．')
        payload=self.blob_path(row['mask_hash']).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=row['mask_hash']:raise ValueError('マスクの破損を検出しました．')
        return SemanticMask.decode(payload),dict(row)
