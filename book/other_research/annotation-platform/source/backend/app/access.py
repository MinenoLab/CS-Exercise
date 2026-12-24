"""プロセス内の信頼境界．現在は認証アダプターがなく，コンテキストはテスト専用．"""
from dataclasses import dataclass
import secrets

class AccessDenied(PermissionError): pass

@dataclass(frozen=True)
class AccessContext:
    user_id: str
    _ticket: str

class Authority:
    def __init__(self):
        self._tickets={}

    def _issue_after_authentication(self,user_id):
        # HTTP入力やCLIの利用者IDをこの関数へ渡してはならない．
        # 将来の検証済み認証アダプター専用．現在の呼出元は内部テストだけ．
        ticket=secrets.token_hex(32)
        self._tickets[ticket]=user_id
        return AccessContext(user_id,ticket)

    def resolve(self,context):
        if not isinstance(context,AccessContext) or self._tickets.get(context._ticket)!=context.user_id:
            raise AccessDenied('有効な内部権限コンテキストが必要です．')
        return context.user_id

ACTIONS={'view','edit','manage','labels','review','approve_reedit','export'}

def require_account(db,authority,context):
    uid=authority.resolve(context)
    user=db.execute('SELECT * FROM users WHERE id=?',(uid,)).fetchone()
    if not user or not user['active']:raise AccessDenied('利用できないアカウントです．')
    return user

def require_system(db,authority,context):
    user=require_account(db,authority,context)
    if not user['system_admin']:raise AccessDenied('システム管理権限が必要です．')
    return user

def require_project(db,authority,context,project,action='view'):
    if type(project) is not str or not project.strip():raise AccessDenied('対象プロジェクトが必要です．')
    if action not in ACTIONS:raise AccessDenied('未定義の操作です．')
    user=require_account(db,authority,context)
    uid=user['id']
    if not db.execute('SELECT 1 FROM projects WHERE id=?',(project,)).fetchone():raise AccessDenied('アクセスできません．')
    if user['system_admin']:return user
    member=db.execute('SELECT role FROM project_memberships WHERE project_id=? AND user_id=?',(project,uid)).fetchone()
    if not member:raise AccessDenied('アクセスできません．')
    role=member['role']
    permitted=(action=='view' or (action=='edit' and role in ('editor','manager')) or (action in ('manage','labels','review','approve_reedit') and role=='manager'))
    if action=='export':
        permitted=bool(db.execute("SELECT 1 FROM project_permissions WHERE project_id=? AND user_id=? AND permission='export'",(project,uid)).fetchone())
    if not permitted:raise AccessDenied('操作権限がありません．')
    return user

from contextlib import contextmanager
_GRANTS={}
@contextmanager
def _write_grant(db,authority,context,project,frame):
    if not db.in_transaction:raise AccessDenied('保存トランザクションが必要です．')
    user=require_project(db,authority,context,project,'edit')
    guard=db.execute('SELECT protected FROM frame_edit_guards WHERE project_id=? AND frame_id=?',(project,frame)).fetchone()
    if guard and guard[0]:raise AccessDenied('保護されたデータです．')
    epoch=getattr(db,'transaction_epoch',None)
    if epoch is None:raise AccessDenied('追跡可能なDB接続が必要です．')
    grant=object();_GRANTS[grant]=(db,project,frame,user['id'],epoch,authority,context)
    try:yield grant
    finally:_GRANTS.pop(grant,None)

def _consume_write_grant(grant,db,project,frame):
    try:entry=_GRANTS.pop(grant,None)
    except TypeError:entry=None
    if not db.in_transaction or not entry or entry[:3]!=(db,project,frame):raise AccessDenied('権限確認済み保存許可が必要です．')
    if entry[4]!=getattr(db,'transaction_epoch',None):raise AccessDenied('保存許可のトランザクションが終了しています．')
    user=require_project(db,entry[5],entry[6],project,'edit')
    guard=db.execute('SELECT protected FROM frame_edit_guards WHERE project_id=? AND frame_id=?',(project,frame)).fetchone()
    if user['id']!=entry[3] or (guard and guard[0]):raise AccessDenied('保存許可が失効しています．')
    return entry[3]
