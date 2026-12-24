"""確認対象版，フレーム確認，不変承認版，新しい再編集作業世代．"""
import json,time,uuid
from .operations import transaction,Operations
from .access import require_project,AccessDenied
from .annotations import ConflictError
from .masks import UNDECIDED
from .auth import audit

def work(db,p,mid):
    row=db.execute('SELECT * FROM media_work WHERE project_id=? AND media_id=?',(p,mid)).fetchone()
    if not row:
        if not db.execute('SELECT 1 FROM media_catalog WHERE project_id=? AND media_id=?',(p,mid)).fetchone():raise KeyError('媒体がありません．')
        db.execute("INSERT INTO media_work VALUES(?,?,0,NULL,'working')",(p,mid));row=db.execute('SELECT * FROM media_work WHERE project_id=? AND media_id=?',(p,mid)).fetchone()
    return row

def media_locked(db,p,mid):
    return db.execute("""SELECT 1 FROM frames f JOIN frame_edit_guards g
        ON g.project_id=f.project_id AND g.frame_id=f.id
        WHERE f.project_id=? AND f.media_id=? AND g.protected=1 LIMIT 1""",(p,mid)).fetchone() is not None


def editable(db,p,mid):
    row=db.execute('SELECT state FROM media_work WHERE project_id=? AND media_id=?',(p,mid)).fetchone()
    if row and row[0]=='approved':raise AccessDenied('確認済みです．管理者がロックを解除してください．')
    if media_locked(db,p,mid):raise AccessDenied('編集がロックされています．')


def _ensure_idle(db,p,mid):
    if db.execute('SELECT 1 FROM edit_presence WHERE project_id=? AND media_id=? AND dirty=1',(p,mid)).fetchone():
        raise ConflictError('未保存の編集があります．保存または明示破棄してください．')
    if db.execute("SELECT 1 FROM ai_jobs WHERE project_id=? AND media_id=? AND state IN ('queued','running','cancel_requested')",(p,mid)).fetchone():
        raise ConflictError('更新中のAIジョブがあります．')


def _protect_frames(db,p,mid):
    db.execute("""INSERT INTO frame_edit_guards SELECT project_id,id,1 FROM frames
        WHERE project_id=? AND media_id=? ON CONFLICT(project_id,frame_id) DO UPDATE SET protected=1""",(p,mid))


def _unprotect_frames(db,p,mid):
    db.execute("""UPDATE frame_edit_guards SET protected=0
        WHERE project_id=? AND frame_id IN (SELECT id FROM frames WHERE project_id=? AND media_id=?)""",(p,p,mid))


def _reopen_approved(db,p,mid):
    db.execute("UPDATE media_work SET state='working',generation=generation+1,current_set=NULL WHERE project_id=? AND media_id=?",(p,mid))


def set_video_lock(db,a,c,p,mid,locked):
    if type(locked) is not bool:raise ValueError('ロック状態が不正です．')
    with transaction(db):
        require_project(db,a,c,p,'manage')
        if not db.execute("SELECT 1 FROM media_versions WHERE project_id=? AND id=? AND kind='video'",(p,mid)).fetchone():
            raise KeyError('動画がありません．')
        if locked:
            _ensure_idle(db,p,mid)
            _protect_frames(db,p,mid)
        else:
            row=db.execute('SELECT state FROM media_work WHERE project_id=? AND media_id=?',(p,mid)).fetchone()
            if row and row[0]=='approved':_reopen_approved(db,p,mid)
            _unprotect_frames(db,p,mid)
        audit(db,c.user_id,'video_lock' if locked else 'video_unlock',p+'/'+mid)


def make_set(db,a,c,p,mid,sid,stride=None):
    with transaction(db):
        require_project(db,a,c,p,'manage');w=work(db,p,mid);editable(db,p,mid)
        if stride is None:
            row=db.execute('SELECT stride FROM project_review_settings WHERE project_id=?',(p,)).fetchone();stride=row[0] if row else 5
        if type(stride) is not int or not 1<=stride<=10000:raise ValueError('確認間隔は1〜10000です．')
        if not db.execute('SELECT 1 FROM class_sets WHERE project_id=? AND id=? AND sealed=1',(p,sid)).fetchone():raise ValueError('クラス定義版を選択してください．')
        count=db.execute('SELECT frame_count FROM media_catalog WHERE project_id=? AND media_id=?',(p,mid)).fetchone()[0]
        targets=list(range(0,count,stride));identifier=uuid.uuid4().hex
        db.execute('INSERT INTO review_sets VALUES(?,?,?,?,?,?,?,?)',(identifier,p,mid,w['generation'],sid,json.dumps(targets),stride,time.time()))
        db.execute('UPDATE media_work SET current_set=? WHERE project_id=? AND media_id=?',(identifier,p,mid))
        db.execute('INSERT INTO project_review_settings VALUES(?,?) ON CONFLICT(project_id) DO UPDATE SET stride=excluded.stride',(p,stride));audit(db,c.user_id,'review_targets',identifier)
        return identifier

def current_set(db,p,mid):
    row=db.execute('SELECT r.* FROM review_sets r JOIN media_work w ON w.current_set=r.id WHERE w.project_id=? AND w.media_id=?',(p,mid)).fetchone()
    if not row:raise ValueError('確認対象集合を管理者が作成してください．')
    return row

def record(db,s,a,c,p,mid,n,expected,no_target=False):
    with transaction(db):
        require_project(db,a,c,p,'edit');editable(db,p,mid);target=current_set(db,p,mid)
        if n not in json.loads(target['targets']):raise ValueError('確認対象フレームではありません．')
        head=db.execute('SELECT revision_id FROM heads WHERE project_id=? AND frame_id=?',(p,mid+':'+str(n))).fetchone()
        if not head or head[0]!=expected:raise ConflictError('保存済みの最新Revisionを確認してください．')
        mask,row=Operations(db,s,a)._read_review(c,p,mid+':'+str(n),head[0])
        if row['class_set']!=target['class_set']:raise ConflictError('確認対象のクラス定義版と異なります．')
        if UNDECIDED in mask.classes:raise ValueError('未判定領域が残っています．背景への明示変換か修正を行ってください．')
        if type(no_target) is not bool:raise ValueError('対象なしの指定が不正です．')
        empty=not any(1<=v<=65533 for v in mask.classes)
        if empty!=no_target:raise ValueError('対象がない画像は「対象なし」で明示確認してください．')
        rid=uuid.uuid4().hex;db.execute('INSERT INTO frame_reviews VALUES(?,?,?,?,?,?,?,?)',(rid,target['id'],n,head[0],target['class_set'],c.user_id,time.time(),int(no_target)));audit(db,c.user_id,'frame_review',rid);return rid

def approve(db,a,c,p,mid):
    with transaction(db):
        require_project(db,a,c,p,'review');editable(db,p,mid);target=current_set(db,p,mid)
        _ensure_idle(db,p,mid)
        frames=[]
        for n in json.loads(target['targets']):
            head=db.execute('SELECT revision_id FROM heads WHERE project_id=? AND frame_id=?',(p,mid+':'+str(n))).fetchone()
            if not head:raise ConflictError('未確認フレームがあります．')
            review=db.execute('SELECT * FROM frame_reviews WHERE set_id=? AND frame_index=? AND revision_id=? AND class_set=? ORDER BY reviewed DESC LIMIT 1',(target['id'],n,head[0],target['class_set'])).fetchone()
            if not review:raise ConflictError('未確認または確認後に変更されたフレームがあります．')
            frames.append(dict(review))
        identifier=uuid.uuid4().hex
        db.execute('INSERT INTO approved_versions VALUES(?,?,?,?,?,?,?)',(identifier,p,mid,target['id'],json.dumps(frames),c.user_id,time.time()))
        db.execute("UPDATE media_work SET state='approved' WHERE project_id=? AND media_id=?",(p,mid))
        _protect_frames(db,p,mid)
        audit(db,c.user_id,'media_approved',identifier);return identifier

def request_reedit(db,a,c,p,mid,reason):
    with transaction(db):
        require_project(db,a,c,p,'edit');w=work(db,p,mid)
        if w['state']!='approved' or not isinstance(reason,str) or not reason.strip():raise ValueError('確認済み媒体と申請理由が必要です．')
        version=db.execute('SELECT id FROM approved_versions WHERE project_id=? AND media_id=? ORDER BY approved DESC LIMIT 1',(p,mid)).fetchone()[0]
        identifier=uuid.uuid4().hex;db.execute("INSERT INTO reedit_requests VALUES(?,?,?,?,?,?,'pending',?,NULL,NULL)",(identifier,p,mid,version,c.user_id,reason.strip(),time.time()));audit(db,c.user_id,'reedit_request',identifier);return identifier

def accept_reedit(db,a,c,p,identifier):
    with transaction(db):
        require_project(db,a,c,p,'approve_reedit');r=db.execute("SELECT * FROM reedit_requests WHERE id=? AND project_id=? AND status='pending'",(identifier,p)).fetchone()
        if not r:raise ConflictError('申請がありません．')
        mid=r['media_id'];w=work(db,p,mid)
        if w['state']!='approved':raise ConflictError('すでに再編集が開始されています．')
        latest=db.execute('SELECT id FROM approved_versions WHERE project_id=? AND media_id=? ORDER BY approved DESC LIMIT 1',(p,mid)).fetchone()[0]
        if latest!=r['approved_version']:raise ConflictError('申請対象の確認済み版が古くなっています．')
        _reopen_approved(db,p,mid)
        _unprotect_frames(db,p,mid)
        db.execute("UPDATE reedit_requests SET status='accepted',decider=?,decided=? WHERE id=?",(c.user_id,time.time(),identifier));audit(db,c.user_id,'reedit_accept',identifier)

def status(db,a,c,p,mid):
    require_project(db,a,c,p)
    w=db.execute('SELECT * FROM media_work WHERE project_id=? AND media_id=?',(p,mid)).fetchone();result=dict(w) if w else dict(state='working',generation=0,current_set=None)
    result['locked']=result['state']=='approved' or media_locked(db,p,mid)
    result['targets']=[];result['records']=[]
    if result['current_set']:
        target=db.execute('SELECT * FROM review_sets WHERE id=?',(result['current_set'],)).fetchone();result['targets']=json.loads(target['targets']);result['class_set']=target['class_set']
        result['records']=[dict(r) for r in db.execute('SELECT r.* FROM frame_reviews r JOIN heads h ON h.revision_id=r.revision_id WHERE r.set_id=? ORDER BY reviewed',(target['id'],))]
    result['confirmed']=len({r['frame_index'] for r in result['records']})
    result['versions']=[dict(r) for r in db.execute('SELECT id,set_id,approver,approved FROM approved_versions WHERE project_id=? AND media_id=? ORDER BY approved DESC',(p,mid))]
    result['requests']=[dict(r) for r in db.execute('SELECT * FROM reedit_requests WHERE project_id=? AND media_id=? ORDER BY created DESC',(p,mid))]
    result['dirty_users']=[r[0] for r in db.execute('SELECT DISTINCT user_id FROM edit_presence WHERE project_id=? AND media_id=? AND dirty=1',(p,mid))];return result
