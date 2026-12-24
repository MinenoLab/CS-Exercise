"""信頼済み内部コンテキストを必須にし，判定と書込を同じトランザクションで行う．"""
from contextlib import contextmanager
import uuid
from .access import require_account, require_system, require_project, _write_grant, AccessDenied
from .annotations import _RevisionStore

@contextmanager
def transaction(db,write=True):
    if db.in_transaction:raise RuntimeError('操作サービスの入れ子呼び出しはできません．')
    db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
    try:
        yield
        db.execute('COMMIT')
    except BaseException:
        if db.in_transaction:db.execute('ROLLBACK')
        raise

def text(value):
    if not isinstance(value,str) or not value.strip():raise ValueError('空でない文字列が必要です．')
    return value.strip()

class Operations:
    def __init__(self,db,settings,authority):
        self.db,self.settings,self.authority=db,settings,authority

    def _require(self,context,project,action='view'):
        return require_project(self.db,self.authority,context,project,action)

    def create_user(self,context,display_name):
        with transaction(self.db):
            require_system(self.db,self.authority,context)
            uid=uuid.uuid4().hex
            self.db.execute('INSERT INTO users(id,display_name) VALUES(?,?)',(uid,text(display_name)))
            return uid

    def get_user(self,context,uid):
        with transaction(self.db,False):
            actor=require_account(self.db,self.authority,context)
            if actor['id']!=uid and not actor['system_admin']:raise AccessDenied('他の利用者情報は取得できません．')
            row=self.db.execute('SELECT * FROM users WHERE id=?',(uid,)).fetchone()
            if not row:raise KeyError(uid)
            return dict(row)

    def update_user(self,context,uid,**changes):
        allowed={'display_name','active','system_admin','can_create_projects'}
        if not changes or not set(changes)<=allowed:raise ValueError('不正な更新項目です．')
        if 'display_name' in changes:changes['display_name']=text(changes['display_name'])
        for key in changes.keys()-{'display_name'}:
            if type(changes[key]) is not bool:raise ValueError('権限値は真偽値で指定してください．')
        with transaction(self.db):
            require_system(self.db,self.authority,context)
            row=self.db.execute('SELECT * FROM users WHERE id=?',(uid,)).fetchone()
            if not row:raise KeyError(uid)
            if row['active'] and row['system_admin'] and (changes.get('active') is False or changes.get('system_admin') is False):
                if self.db.execute('SELECT count(*) FROM users WHERE active=1 AND system_admin=1').fetchone()[0]<=1:
                    raise ValueError('最後の有効なシステム管理者は解除できません．')
            self.db.execute('UPDATE users SET '+','.join(k+'=?' for k in changes)+' WHERE id=?',(*changes.values(),uid))
            _ensure_managers(self.db)

    def create_project(self,context,name,description=''):
        if not isinstance(description,str):raise ValueError('説明は文字列で指定してください．')
        with transaction(self.db):
            user=require_account(self.db,self.authority,context)
            if not (user['system_admin'] or user['can_create_projects']):raise AccessDenied('作成権限がありません．')
            pid=uuid.uuid4().hex
            self.db.execute('INSERT INTO projects(id,name,description) VALUES(?,?,?)',(pid,text(name),description))
            self.db.execute("INSERT INTO project_memberships VALUES(?,?,'manager')",(pid,user['id']))
            self.db.execute("INSERT INTO project_permissions VALUES(?,?,'export')",(pid,user['id']))
            return pid

    def get_project(self,context,project):
        with transaction(self.db,False):
            self._require(context,project)
            return dict(self.db.execute('SELECT * FROM projects WHERE id=?',(project,)).fetchone())

    def update_project(self,context,project,name,description):
        if not isinstance(description,str):raise ValueError('説明は文字列で指定してください．')
        with transaction(self.db):
            self._require(context,project,'manage')
            self.db.execute('UPDATE projects SET name=?,description=? WHERE id=?',(text(name),description,project))

    def set_member(self,context,project,user_id,role):
        if role not in ('manager','editor','viewer',None):raise ValueError('未定義のロールです．')
        with transaction(self.db):
            self._require(context,project,'manage')
            if not self.db.execute('SELECT 1 FROM users WHERE id=?',(user_id,)).fetchone():raise KeyError(user_id)
            old=self.db.execute('SELECT role FROM project_memberships WHERE project_id=? AND user_id=?',(project,user_id)).fetchone()
            if old and old[0]=='manager' and role!='manager':
                if self.db.execute("SELECT count(*) FROM project_memberships WHERE project_id=? AND role='manager'",(project,)).fetchone()[0]<=1:
                    raise ValueError('最後のプロジェクト管理者は解除できません．')
            if role is None:self.db.execute('DELETE FROM project_memberships WHERE project_id=? AND user_id=?',(project,user_id))
            else:self.db.execute('INSERT INTO project_memberships VALUES(?,?,?) ON CONFLICT(project_id,user_id) DO UPDATE SET role=excluded.role',(project,user_id,role))
            _ensure_managers(self.db)

    def members(self,context,project):
        with transaction(self.db,False):
            self._require(context,project,'manage')
            return [dict(r) for r in self.db.execute('SELECT user_id,role FROM project_memberships WHERE project_id=?',(project,))]

    def set_permission(self,context,project,user_id,permission,enabled):
        if permission!='export' or type(enabled) is not bool:raise ValueError('未定義の権限または値です．')
        with transaction(self.db):
            self._require(context,project,'manage')
            if enabled:self.db.execute('INSERT OR IGNORE INTO project_permissions VALUES(?,?,?)',(project,user_id,permission))
            else:self.db.execute('DELETE FROM project_permissions WHERE project_id=? AND user_id=? AND permission=?',(project,user_id,permission))

    def check(self,context,project,action):
        with transaction(self.db,False):self._require(context,project,action)

    def create_class_set(self,context,project,definitions):
        # 定義はクラス値・名称・色．既存IDの意味変更は将来の変換・承認処理で扱う．
        values=[d['value'] for d in definitions]
        if len(set(values))!=len(values):raise ValueError('クラス値が重複しています．')
        with transaction(self.db):
            self._require(context,project,'labels')
            sid=uuid.uuid4().hex
            self.db.execute('INSERT INTO class_sets VALUES(?,?,0)',(project,sid))
            for d in definitions:
                if type(d['value']) is not int:raise ValueError('クラス値は整数です．')
                if not self.db.execute('SELECT 1 FROM class_registry WHERE project_id=? AND value=?',(project,d['value'])).fetchone():
                    self.db.execute('INSERT INTO class_registry VALUES(?,?,?)',(project,d['value'],uuid.uuid4().hex))
                self.db.execute('INSERT INTO classes VALUES(?,?,?,?,?)',(project,sid,d['value'],text(d['name']),d['color']))
            self.db.execute('UPDATE class_sets SET sealed=1 WHERE project_id=? AND id=?',(project,sid))
            return sid

    def save(self,context,project,frame,class_set,mask,objects,expected_revision=None,provenance=None):
        repo=_RevisionStore(self.db,self.settings)
        # 拒否された要求はファイル準備前に終了する．準備中の失効は最終確定時に再判定．
        with transaction(self.db,False):
            self._require(context,project,'edit')
            guard=self.db.execute('SELECT protected FROM frame_edit_guards WHERE project_id=? AND frame_id=?',(project,frame)).fetchone()
            if guard and guard[0]:raise AccessDenied('保護されたデータです．')
        prepared=repo.prepare(mask,objects,provenance)
        with transaction(self.db):
            with _write_grant(self.db,self.authority,context,project,frame) as grant:
                return repo.save(project,frame,class_set,mask,objects,grant,expected_revision,provenance,prepared=prepared)

    def _read_review(self,context,project,frame,revision):
        self._require(context,project)
        return _RevisionStore(self.db,self.settings).read(project,frame,revision)

    def read(self,context,project,frame,revision):
        with transaction(self.db,False):
            self._require(context,project)
            return _RevisionStore(self.db,self.settings).read(project,frame,revision)


def bootstrap_first_admin(db,display_name):
    """ローカル管理CLI専用．自動実行しない．認証済みセッションは生成しない．"""
    with transaction(db):
        if db.execute('SELECT 1 FROM users LIMIT 1').fetchone():raise ValueError('初期登録は空のusersに一度だけ実行できます．')
        uid=uuid.uuid4().hex
        db.execute('INSERT INTO users(id,display_name,system_admin) VALUES(?,?,1)',(uid,text(display_name)))
        return uid

def _ensure_managers(db):
    if not db.execute('SELECT 1 FROM users WHERE active=1 AND system_admin=1').fetchone():
        raise ValueError('有効なシステム管理者が必要です．')
    missing=db.execute("SELECT p.id FROM projects p WHERE NOT EXISTS(SELECT 1 FROM project_memberships m JOIN users u ON u.id=m.user_id WHERE m.project_id=p.id AND m.role='manager' AND u.active=1) LIMIT 1").fetchone()
    if missing:raise ValueError('有効なプロジェクト管理者を先に引き継いでください．')
