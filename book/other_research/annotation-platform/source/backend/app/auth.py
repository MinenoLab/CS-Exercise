"""外部入力IDからコンテキストを発行しない，DBセッション認証．"""
import hashlib,hmac,secrets,time,re
from .operations import transaction
from .access import AccessDenied

def password_hash(password):
    if not isinstance(password,str) or not 12<=len(password)<=256:raise ValueError('パスワードは12〜256文字です．')
    salt=secrets.token_bytes(16)
    digest=hashlib.scrypt(password.encode(),salt=salt,n=16384,r=8,p=1)
    return salt.hex()+':'+digest.hex()

def verify(password,stored):
    try:
        salt,digest=stored.split(':')
        actual=hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=16384,r=8,p=1)
        return hmac.compare_digest(actual.hex(),digest)
    except (ValueError,AttributeError):return False

def username(value):
    if not isinstance(value,str) or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,64}',value):raise ValueError('ユーザー名は半角英数・_.-の64文字以内です．')
    return value.lower()

def token_hash(token):return hashlib.sha256(token.encode()).hexdigest()
def audit(db,uid,action,target=''):
    db.execute('INSERT INTO audit_log(user_id,action,target,created) VALUES(?,?,?,?)',(uid,action,str(target),int(time.time())))

def authenticate(db,token):
    row=db.execute('SELECT s.*,u.active FROM sessions s JOIN users u ON u.id=s.user_id WHERE token_hash=? AND expires>?',(token_hash(token),int(time.time()))).fetchone()
    if not row or not row['active']:raise AccessDenied('ログインが必要です．')
    return row

def login(db,name,password,peer,lifetime):
    name=username(name);now=int(time.time());keys=['ip:'+peer,'account:'+name]
    with transaction(db):
        for key in keys:
            row=db.execute('SELECT * FROM login_attempts WHERE key=?',(key,)).fetchone()
            if row and row['until_time']>now and row['count']>=(30 if key.startswith('ip:') else 8):raise AccessDenied('ログイン試行が多いため15分後にお試しください．')
        row=db.execute('SELECT c.*,u.active FROM credentials c JOIN users u ON u.id=c.user_id WHERE username=?',(name,)).fetchone()
        # 存在しないアカウントも同じコストで照合する．
        stored=row['password_hash'] if row else '00'*16+':'+'00'*64
        valid=verify(password,stored) and row and row['active']
        if not valid:
            for key in keys:db.execute('INSERT INTO login_attempts VALUES(?,1,?) ON CONFLICT(key) DO UPDATE SET count=CASE WHEN until_time<=? THEN 1 ELSE count+1 END,until_time=?',(key,now+900,now,now+900))
            audit(db,None,'login_failed',name)
        else:
            db.execute('DELETE FROM login_attempts WHERE key=?',(keys[1],))
            token=secrets.token_urlsafe(32);csrf=secrets.token_urlsafe(32)
            db.execute('DELETE FROM sessions WHERE expires<=?',(now,))
            db.execute('INSERT INTO sessions VALUES(?,?,?,?)',(token_hash(token),row['user_id'],csrf,now+lifetime))
            audit(db,row['user_id'],'login')
    if not valid:raise AccessDenied('ユーザー名またはパスワードを確認してください．')
    return token,csrf
