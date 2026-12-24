"""専用Webアプリ．すべてのデータ経路で認証・プロジェクト認可を行う．"""
from pathlib import Path
import hmac,json,secrets,sqlite3,tomllib,subprocess
from fastapi import FastAPI,Request,HTTPException,UploadFile,File,Depends
from fastapi.responses import FileResponse,JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .database import database
from .settings import Settings,safe_path
from .access import Authority,AccessDenied,require_project,require_system
from .operations import Operations,transaction
from .annotations import ConflictError
from .masks import SemanticMask
from .auth import authenticate,login,username,password_hash,verify,token_hash,audit
from .media import register,frame_path,inside

class BodyLimit:
    def __init__(self,app,limit):self.app,self.limit=app,limit
    async def __call__(self,scope,receive,send):
        if scope['type']!='http':return await self.app(scope,receive,send)
        total=0
        async def bounded():
            nonlocal total
            message=await receive()
            total+=len(message.get('body',b''))
            if total>self.limit:raise HTTPException(413,'リクエストのサイズ上限を超えています．')
            return message
        await self.app(scope,bounded,send)

def create_web_app(config_path,web_path=None):
    config_path=Path(config_path);settings=Settings.load(config_path)
    options=tomllib.loads(Path(web_path or settings.code_dir/'config/web.toml').read_text())
    roots=[safe_path(p) for p in options['import_roots']]
    if any(not p.is_dir() for p in roots):raise ValueError('取り込み許可フォルダがありません．')
    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None);app.state.settings=settings
    app.add_middleware(BodyLimit,limit=options['max_upload_bytes']+1048576)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=options['allowed_hosts'])
    def dbdep():
        with database(config_path) as pair:yield pair
    def access(request:Request,pair=Depends(dbdep)):
        db,s=pair
        try:session=authenticate(db,request.cookies.get('session',''))
        except AccessDenied:raise HTTPException(401,'ログインが必要です．')
        if request.method not in ('GET','HEAD'):
            if not hmac.compare_digest(request.headers.get('x-csrf-token',''),session['csrf']):raise HTTPException(403,'CSRF検証に失敗しました．')
        authority=Authority();ctx=authority._issue_after_authentication(session['user_id'])
        return db,s,authority,ctx,session
    @app.middleware('http')
    async def security(request,call_next):
        origin=request.headers.get('origin')
        if request.method not in ('GET','HEAD') and origin and origin!=str(request.base_url).rstrip('/'):
            return JSONResponse({'detail':'送信元が一致しません．'},status_code=403)
        response=await call_next(request)
        response.headers.update({'Content-Security-Policy':"default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'; object-src 'none'",'X-Content-Type-Options':'nosniff','Referrer-Policy':'same-origin','Cache-Control':'no-store'})
        return response
    @app.exception_handler(AccessDenied)
    async def denied(req,exc):return JSONResponse({'detail':str(exc)},status_code=403)
    @app.exception_handler(ConflictError)
    async def conflict(req,exc):return JSONResponse({'detail':str(exc)},status_code=409)
    for exception,code in ((ValueError,400),(KeyError,404),(sqlite3.IntegrityError,409),(subprocess.SubprocessError,400)):
        async def error(req,exc,code=code):return JSONResponse({'detail':'入力またはデータ状態を確認してください．' if isinstance(exc,(sqlite3.IntegrityError,subprocess.SubprocessError)) else str(exc)},status_code=code)
        app.add_exception_handler(exception,error)
    @app.get('/')
    def page():return FileResponse(settings.code_dir/'frontend/index.html')
    @app.get('/app.js')
    def js():return FileResponse(settings.code_dir/'frontend/src/main.js',media_type='text/javascript')
    @app.get('/video-editor.js')
    def video_editor_js():
        return FileResponse(settings.code_dir/'frontend/src/video-editor.js',media_type='text/javascript')
    @app.get('/style.css')
    def css():return FileResponse(settings.code_dir/'frontend/style.css')
    @app.get('/api/session')
    def session(request:Request,pair=Depends(dbdep)):
        db,s=pair
        try:
            ss=authenticate(db,request.cookies.get('session',''));u=dict(db.execute('SELECT * FROM users WHERE id=?',(ss['user_id'],)).fetchone())
            return dict(user=u,csrf=ss['csrf'])
        except AccessDenied:
            csrf=secrets.token_urlsafe(32);res=JSONResponse(dict(user=None,csrf=csrf));res.set_cookie('precsrf',csrf,httponly=True,secure=options['secure_cookie'],samesite='strict');return res
    @app.post('/api/login')
    async def signin(request:Request,pair=Depends(dbdep)):
        if not request.cookies.get('precsrf') or not hmac.compare_digest(request.cookies['precsrf'],request.headers.get('x-csrf-token','')):raise HTTPException(403,'CSRF検証に失敗しました．')
        data=await request.json()
        if not isinstance(data.get('password'),str) or len(data['password'])>256:raise ValueError('認証情報が不正です．')
        token,csrf=login(pair[0],data['username'],data['password'],request.client.host,options['session_seconds'])
        # 再ログイン時も以前のセッションを失効する．
        pair[0].execute('DELETE FROM sessions WHERE token_hash=?',(token_hash(request.cookies.get('session','')),))
        res=JSONResponse({'csrf':csrf});res.set_cookie('session',token,httponly=True,secure=options['secure_cookie'],samesite='strict',max_age=options['session_seconds']);res.delete_cookie('precsrf');return res
    @app.post('/api/logout')
    def logout(x=Depends(access)):
        db,s,a,c,ss=x
        with transaction(db):db.execute('DELETE FROM sessions WHERE token_hash=?',(ss['token_hash'],));audit(db,c.user_id,'logout')
        res=JSONResponse({'ok':True});res.delete_cookie('session');return res
    @app.post('/api/password')
    async def password(request:Request,x=Depends(access)):
        db,s,a,c,ss=x;data=await request.json();row=db.execute('SELECT * FROM credentials WHERE user_id=?',(c.user_id,)).fetchone()
        if not verify(data.get('old',''),row['password_hash']):raise AccessDenied('現在のパスワードを確認してください．')
        hashed=password_hash(data['password'])
        with transaction(db):
            authenticate(db,request.cookies.get('session',''))
            db.execute('UPDATE credentials SET password_hash=? WHERE user_id=?',(hashed,c.user_id));audit(db,c.user_id,'password_change')
        return {'ok':True}
    @app.get('/api/projects')
    def projects(x=Depends(access)):
        db,s,a,c,ss=x;u=db.execute('SELECT * FROM users WHERE id=?',(c.user_id,)).fetchone()
        hidden=set(options.get('hidden_project_ids',[]))
        rows=db.execute('SELECT p.* FROM projects p WHERE ? OR EXISTS(SELECT 1 FROM project_memberships m WHERE m.project_id=p.id AND m.user_id=?)',(u['system_admin'],c.user_id))
        return [dict(r) for r in rows if r['id'] not in hidden]
    @app.post('/api/projects')
    async def project_add(request:Request,x=Depends(access)):
        db,s,a,c,ss=x;d=await request.json();pid=Operations(db,s,a).create_project(c,d['name'],d.get('description',''));audit(db,c.user_id,'project_create',pid);return {'id':pid}
    @app.post('/api/projects/{p}/settings')
    async def project_edit(p:str,request:Request,x=Depends(access)):
        db,s,a,c,ss=x;d=await request.json();Operations(db,s,a).update_project(c,p,d['name'],d.get('description',''));audit(db,c.user_id,'project_update',p);return {'ok':True}
    @app.get('/api/users')
    def users(x=Depends(access)):
        db,s,a,c,ss=x;require_system(db,a,c);return [dict(r) for r in db.execute('SELECT u.*,c.username FROM users u LEFT JOIN credentials c ON c.user_id=u.id')]
    @app.post('/api/users')
    async def user_add(request:Request,x=Depends(access)):
        db,s,a,c,ss=x;d=await request.json();require_system(db,a,c);name=username(d['username']);hashed=password_hash(d['password']);ops=Operations(db,s,a)
        # 登録と認証情報は一括確定．
        with transaction(db):
            require_system(db,a,c)
            import uuid
            uid=uuid.uuid4().hex;db.execute('INSERT INTO users(id,display_name) VALUES(?,?)',(uid,d['display_name'].strip()));db.execute('INSERT INTO credentials VALUES(?,?,?)',(uid,name,hashed));audit(db,c.user_id,'user_create',uid)
        return {'id':uid}
    @app.post('/api/users/{uid}')
    async def user_edit(uid:str,request:Request,x=Depends(access)):
        db,s,a,c,ss=x;d=await request.json();Operations(db,s,a).update_user(c,uid,**d);audit(db,c.user_id,'user_update',uid);return {'ok':True}
    @app.get('/api/projects/{p}/capabilities')
    def capabilities(p:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p)
        result={}
        for action in ('edit','manage','labels','review','approve_reedit','export'):
            try:require_project(db,a,c,p,action);result[action]=True
            except AccessDenied:result[action]=False
        return result
    @app.get('/api/projects/{p}/members')
    def members(p:str,x=Depends(access)):
        db,s,a,c,ss=x;return Operations(db,s,a).members(c,p)
    @app.post('/api/projects/{p}/members')
    async def member(p:str,request:Request,x=Depends(access)):
        db,s,a,c,ss=x;d=await request.json();Operations(db,s,a).set_member(c,p,d['user_id'],d.get('role'));audit(db,c.user_id,'membership',p+'/'+d['user_id']);return {'ok':True}
    @app.get('/api/projects/{p}/classes')
    def classes(p:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p)
        return class_data(db,p)
    @app.post('/api/projects/{p}/classes')
    async def class_add(p:str,request:Request,x=Depends(access)):
        db,s,a,c,ss=x;d=await request.json();sid=Operations(db,s,a).create_class_set(c,p,d['classes']);audit(db,c.user_id,'class_set',p+'/'+sid);return {'id':sid}
    @app.get('/api/projects/{p}/media')
    def media_list(p:str,x=Depends(access)):
        db,s,a,c,ss=x
        require_project(db,a,c,p)
        return [dict(r) for r in db.execute("""SELECT c.*,v.kind,coalesce(w.state,'working') AS review_state,
            CASE WHEN w.state='approved' THEN 1 ELSE EXISTS (
                SELECT 1 FROM frames f JOIN frame_edit_guards g ON g.project_id=f.project_id AND g.frame_id=f.id
                WHERE f.project_id=c.project_id AND f.media_id=c.media_id AND g.protected=1
            ) END AS locked
            FROM media_catalog c JOIN media_versions v ON v.project_id=c.project_id AND v.id=c.media_id
            LEFT JOIN media_work w ON w.project_id=c.project_id AND w.media_id=c.media_id
            WHERE c.project_id=? ORDER BY c.rowid""",(p,))]
    @app.post('/api/projects/{p}/media/{mid}/lock')
    def video_lock(p:str,mid:str,data:dict,x=Depends(access)):
        from .reviews import set_video_lock
        db,s,a,c,ss=x
        set_video_lock(db,a,c,p,mid,data.get('locked'))
        return {'locked':data['locked']}
    @app.post('/api/projects/{p}/media')
    def upload(p:str,file:UploadFile=File(...),x=Depends(access)):
        db,s,a,c,ss=x;return {'id':register(db,s,a,c,p,file.file,file.filename,options['max_upload_bytes'])}
    @app.get('/api/projects/{p}/imports')
    def imports(p:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p,'edit')
        return [{'root':i,'name':f.name} for i,r in enumerate(roots) for f in r.iterdir() if f.is_file() and not f.is_symlink() and f.suffix.lower() in ('.jpg','.jpeg','.png','.mp4','.mov','.avi','.webm')]
    @app.post('/api/projects/{p}/imports')
    async def import_file(p:str,request:Request,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p,'edit');d=await request.json();idx=d['root'];name=d['name']
        if type(idx) is not int or not 0<=idx<len(roots) or not isinstance(name,str) or Path(name).name!=name:raise ValueError('取り込み対象が不正です．')
        source=inside(roots[idx],name)
        if source.is_symlink() or not source.is_file():raise ValueError('通常ファイルのみ取り込めます．')
        from starlette.concurrency import run_in_threadpool
        with source.open('rb') as f:return {'id':await run_in_threadpool(register,db,s,a,c,p,f,name,options['max_upload_bytes'])}
    @app.get('/api/projects/{p}/media/{mid}/frames/{n}/image')
    def image(p:str,mid:str,n:int,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p);return FileResponse(frame_path(db,s,p,mid,n),media_type='image/png')
    @app.get('/api/projects/{p}/media/{mid}/preview-video')
    def preview_video(p:str,mid:str,x=Depends(access)):
        db,s,a,c,ss=x
        require_project(db,a,c,p)
        row=db.execute("""SELECT m.source_key,c.name FROM media_versions m JOIN media_catalog c
            ON c.project_id=m.project_id AND c.media_id=m.id
            WHERE m.project_id=? AND m.id=? AND m.kind='video'""",(p,mid)).fetchone()
        if not row:raise KeyError('動画がありません．')
        content_type={'.mp4':'video/mp4','.m4v':'video/mp4','.mov':'video/quicktime',
                      '.webm':'video/webm','.mkv':'video/x-matroska','.avi':'video/x-msvideo'}
        return FileResponse(inside(s.data_dir,row['source_key']),
                            media_type=content_type.get(Path(row['name']).suffix.lower(),'video/mp4'))
    @app.get('/api/projects/{p}/media/{mid}/frames/{n}/edit-thumbnail')
    def edit_thumbnail(p:str,mid:str,n:int,x=Depends(access)):
        from .media import editor_thumbnail
        db,s,a,c,ss=x
        require_project(db,a,c,p)
        return FileResponse(editor_thumbnail(db,s,p,mid,n),media_type='image/jpeg')

    def speech_source(db,s,p,mid):
        row=db.execute("""SELECT m.source_key,f.pts FROM media_versions m
            JOIN frame_sources f ON f.project_id=m.project_id AND f.media_id=m.id AND f.frame_index=0
            WHERE m.project_id=? AND m.id=? AND m.kind='video' AND f.source_media=m.id""",(p,mid)).fetchone()
        if not row:raise KeyError('元動画がありません．')
        return inside(s.data_dir,row['source_key']),row['pts']

    @app.get('/api/projects/{p}/media/{mid}/transcript')
    def video_transcript(p:str,mid:str,x=Depends(access)):
        from .transcripts import transcript_status
        db,s,a,c,ss=x
        require_project(db,a,c,p)
        speech_source(db,s,p,mid)
        return transcript_status(s,p,mid)

    @app.post('/api/projects/{p}/media/{mid}/transcript')
    def prepare_transcript(p:str,mid:str,x=Depends(access)):
        from .transcripts import start_transcript
        db,s,a,c,ss=x
        require_project(db,a,c,p,'edit')
        source,pts=speech_source(db,s,p,mid)
        return start_transcript(s,p,mid,source,pts)

    @app.get('/api/projects/{p}/media/{mid}/thumbnail')
    def thumbnail(p:str,mid:str,x=Depends(access)):
        from PIL import Image
        import io
        from fastapi.responses import Response
        db,s,a,c,ss=x;require_project(db,a,c,p)
        with Image.open(frame_path(db,s,p,mid,0)) as im:
            im.thumbnail((240,160));buffer=io.BytesIO();im.convert('RGB').save(buffer,format='JPEG',quality=80)
        return Response(buffer.getvalue(),media_type='image/jpeg')
    @app.get('/api/projects/{p}/media/{mid}/frames/{n}/mask')
    def mask(p:str,mid:str,n:int,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p);frame=mid+':'+str(n)
        info=db.execute('SELECT * FROM frames WHERE project_id=? AND id=?',(p,frame)).fetchone()
        if not info:raise KeyError('フレームがありません．')
        head=db.execute('SELECT revision_id FROM heads WHERE project_id=? AND frame_id=?',(p,frame)).fetchone()
        if not head:return {'revision':None,'width':info['width'],'height':info['height'],'classes':None,'owners':None,'class_set':None,'objects':{}}
        m,r=Operations(db,s,a).read(c,p,frame,head[0]);return {'revision':head[0],'width':m.width,'height':m.height,'classes':m.classes,'owners':m.owners,'class_set':r['class_set'],'objects':json.loads(r['objects_json'])}
    @app.post('/api/projects/{p}/media/{mid}/frames/{n}/mask')
    async def save(p:str,mid:str,n:int,request:Request,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p,'edit');d=await request.json();m=SemanticMask(d['width'],d['height'],d['classes'],d['owners']);objects={int(k):v for k,v in d.get('objects',{}).items()}
        rid=Operations(db,s,a).save(c,p,mid+':'+str(n),d['class_set'],m,objects,d.get('expected_revision'));audit(db,c.user_id,'revision_save',rid)
        db.execute('UPDATE edit_presence SET dirty=0 WHERE project_id=? AND media_id=? AND session_hash=? AND generation=?',(p,mid,ss['token_hash'],d.get('edit_generation',-1)))
        return {'revision':rid}
    @app.get('/api/projects/{p}/media/{mid}/mapping')
    def mapping(p:str,mid:str,x=Depends(access)):
        from .media import mappings
        db,s,a,c,ss=x;require_project(db,a,c,p);return mappings(db,p,mid)
    @app.post('/api/projects/{p}/media/{mid}/edits')
    def edit(p:str,mid:str,data:dict,x=Depends(access)):
        from .media import edit_media
        db,s,a,c,ss=x;return {'id':edit_media(db,s,a,c,p,mid,data['ranges'],data.get('name'))}
    @app.get('/api/projects/{p}/jobs')
    def jobs(p:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p)
        return [dict(r) for r in db.execute('SELECT id,media_id,user_id,model,state,progress,error,created,started,finished,object_id,class_value FROM ai_jobs WHERE project_id=? ORDER BY created DESC LIMIT 100',(p,))]
    @app.post('/api/projects/{p}/jobs')
    def add_job(p:str,data:dict,x=Depends(access)):
        from .ai import enqueue
        db,s,a,c,ss=x;return {'id':enqueue(db,s,a,c,p,data)}
    @app.post('/api/projects/{p}/jobs/{jid}/cancel')
    def cancel_job(p:str,jid:str,x=Depends(access)):
        from .ai import cancel
        db,s,a,c,ss=x;cancel(db,a,c,p,jid);return {'ok':True}
    @app.get('/api/projects/{p}/jobs/{jid}')
    def job_status(p:str,jid:str,x=Depends(access)):
        from .ai import get_job
        db,s,a,c,ss=x;r=dict(get_job(db,a,c,p,jid));r['request']=json.loads(r.pop('request_json'));r.pop('worker_token',None)
        r['candidates']=[dict(v) for v in db.execute('SELECT frame_index,state,applied_revision FROM ai_candidates WHERE job_id=? ORDER BY frame_index',(jid,))];return r
    @app.get('/api/projects/{p}/jobs/{jid}/candidates/{n}')
    def candidate(p:str,jid:str,n:int,x=Depends(access)):
        from .ai import get_job,decode_candidate
        from .annotations import _RevisionStore
        db,s,a,c,ss=x;job=get_job(db,a,c,p,jid)
        if job['state']!='completed':raise ConflictError('完了したジョブだけ表示できます．')
        row=db.execute("SELECT * FROM ai_candidates WHERE job_id=? AND frame_index=? AND state='pending'",(jid,n)).fetchone()
        if not row:raise KeyError('候補がありません．')
        m=decode_candidate(_RevisionStore(db,s),row);return {'classes':m.classes,'owners':m.owners,'width':m.width,'height':m.height,'parent_revision':row['parent_revision']}
    @app.post('/api/projects/{p}/jobs/{jid}/apply')
    def apply_job(p:str,jid:str,data:dict,x=Depends(access)):
        from .ai import apply
        db,s,a,c,ss=x;return {'revisions':apply(db,s,a,c,p,jid,data['frames'])}
    @app.post('/api/projects/{p}/jobs/{jid}/discard')
    def discard_job(p:str,jid:str,data:dict,x=Depends(access)):
        from .ai import discard
        db,s,a,c,ss=x;discard(db,a,c,p,jid,data['frames']);return {'ok':True}
    @app.post('/api/projects/{p}/media/{mid}/frames/{n}/delete-object')
    def remove_object(p:str,mid:str,n:int,data:dict,x=Depends(access)):
        from .ai import delete_object
        db,s,a,c,ss=x;return {'revision':delete_object(Operations(db,s,a),c,p,mid,n,data['object_id'],data['expected_revision'])}
    @app.get('/api/projects/{p}/media/{mid}/review')
    def review_state(p:str,mid:str,x=Depends(access)):
        from .reviews import status
        db,s,a,c,ss=x;return status(db,a,c,p,mid)
    @app.post('/api/projects/{p}/media/{mid}/presence')
    def presence(p:str,mid:str,data:dict,x=Depends(access)):
        from .reviews import editable
        db,s,a,c,ss=x
        with transaction(db):
            require_project(db,a,c,p,'edit')
            if type(data['dirty']) is not bool:raise ValueError('状態が不正です．')
            if data['dirty']:editable(db,p,mid)
            db.execute('INSERT INTO edit_presence(project_id,media_id,session_hash,user_id,dirty) VALUES(?,?,?,?,?) ON CONFLICT(project_id,media_id,session_hash) DO UPDATE SET dirty=excluded.dirty,generation=generation+1',(p,mid,ss['token_hash'],c.user_id,int(data['dirty'])))
            return {'generation':db.execute('SELECT generation FROM edit_presence WHERE project_id=? AND media_id=? AND session_hash=?',(p,mid,ss['token_hash'])).fetchone()[0]}
    @app.post('/api/projects/{p}/media/{mid}/review-targets')
    def targets(p:str,mid:str,data:dict,x=Depends(access)):
        from .reviews import make_set
        db,s,a,c,ss=x;return {'id':make_set(db,a,c,p,mid,data['class_set'],data.get('stride'))}
    @app.post('/api/projects/{p}/media/{mid}/frames/{n}/review')
    def review_frame(p:str,mid:str,n:int,data:dict,x=Depends(access)):
        from .reviews import record
        db,s,a,c,ss=x;return {'id':record(db,s,a,c,p,mid,n,data['expected_revision'],data.get('no_target',False))}
    @app.post('/api/projects/{p}/media/{mid}/frames/{n}/resolve-undecided')
    def resolve_undecided(p:str,mid:str,n:int,data:dict,x=Depends(access)):
        db,s,a,c,ss=x;ops=Operations(db,s,a);m,r=ops.read(c,p,mid+':'+str(n),data['expected_revision'])
        converted=SemanticMask(m.width,m.height,tuple(0 if v==65534 else v for v in m.classes),m.owners)
        return {'revision':ops.save(c,p,mid+':'+str(n),r['class_set'],converted,{int(k):v for k,v in json.loads(r['objects_json']).items()},data['expected_revision'],{'explicit_undecided_to_background':True})}
    @app.post('/api/projects/{p}/media/{mid}/approve')
    def approve_media(p:str,mid:str,x=Depends(access)):
        from .reviews import approve
        db,s,a,c,ss=x;return {'id':approve(db,a,c,p,mid)}
    @app.post('/api/projects/{p}/media/{mid}/reedit')
    def reedit(p:str,mid:str,data:dict,x=Depends(access)):
        from .reviews import request_reedit
        db,s,a,c,ss=x;return {'id':request_reedit(db,a,c,p,mid,data['reason'])}
    @app.post('/api/projects/{p}/reedit/{identifier}/accept')
    def accept(p:str,identifier:str,x=Depends(access)):
        from .reviews import accept_reedit
        db,s,a,c,ss=x;accept_reedit(db,a,c,p,identifier);return {'ok':True}
    @app.get('/api/projects/{p}/approved')
    def approved(p:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p);return [dict(r) for r in db.execute('SELECT v.id,v.media_id,v.set_id,v.approved,v.approver,c.name,json_array_length(v.snapshot) AS frames FROM approved_versions v JOIN media_catalog c ON c.project_id=v.project_id AND c.media_id=v.media_id WHERE v.project_id=? ORDER BY approved DESC',(p,))]
    @app.get('/api/projects/{p}/approved/{vid}')
    def approved_version(p:str,vid:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p);row=db.execute('SELECT * FROM approved_versions WHERE project_id=? AND id=?',(p,vid)).fetchone()
        if not row:raise KeyError('確認済み版がありません．')
        r=dict(row);r['snapshot']=json.loads(r['snapshot']);return r
    @app.get('/api/projects/{p}/media/{mid}/frames/{n}/revisions/{rid}')
    def old_mask(p:str,mid:str,n:int,rid:str,x=Depends(access)):
        db,s,a,c,ss=x;m,r=Operations(db,s,a).read(c,p,mid+':'+str(n),rid);return {'classes':m.classes,'owners':m.owners,'class_set':r['class_set'],'revision':rid}
    @app.post('/api/projects/{p}/exports')
    def export_request(p:str,data:dict,x=Depends(access)):
        from .exports import request_export
        db,s,a,c,ss=x;return {'id':request_export(db,a,c,p,data['versions'],data['format'],data.get('allow_lossy',False))}
    @app.get('/api/projects/{p}/exports')
    def export_history(p:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p,'export');return [dict(r) for r in db.execute('SELECT id,format,state,progress,error,report,created FROM export_jobs WHERE project_id=? ORDER BY created DESC LIMIT 100',(p,))]
    @app.get('/api/projects/{p}/exports/{eid}/download')
    def export_download(p:str,eid:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p,'export');row=db.execute("SELECT artifact FROM export_jobs WHERE id=? AND project_id=? AND state='completed'",(eid,p)).fetchone()
        if not row:raise KeyError('出力が完了していません．')
        return FileResponse(inside(s.data_dir,row[0]),filename=eid+'.zip',media_type='application/zip')
    @app.post('/api/projects/{p}/permissions')
    def permissions(p:str,data:dict,x=Depends(access)):
        db,s,a,c,ss=x;Operations(db,s,a).set_permission(c,p,data['user_id'],'export',data['enabled']);return {'ok':True}
    @app.get('/api/admin/backups')
    def backups_status(x=Depends(access)):
        from .backups import backup_status
        db,s,a,c,ss=x;require_system(db,a,c);return backup_status(s)
    @app.get('/api/projects/{p}/review-history')
    def review_history(p:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p);return [dict(r) for r in db.execute('SELECT f.* FROM frame_reviews f JOIN review_sets s ON s.id=f.set_id WHERE s.project_id=? ORDER BY reviewed DESC LIMIT 300',(p,))]
    @app.post('/api/projects/{p}/media/{mid}/clear-abandoned-edit')
    def clear_abandoned(p:str,mid:str,data:dict,x=Depends(access)):
        db,s,a,c,ss=x
        with transaction(db):
            require_project(db,a,c,p,'manage')
            if not isinstance(data.get('reason'),str) or not data['reason'].strip():raise ValueError('破棄理由が必要です．')
            db.execute('UPDATE edit_presence SET dirty=0,generation=generation+1 WHERE project_id=? AND media_id=? AND user_id=?',(p,mid,data['user_id']));audit(db,c.user_id,'abandoned_edit_explicit_discard',p+'/'+mid+'/'+data['user_id']+'/'+data['reason'])
        return {'ok':True}
    @app.get('/api/projects/{p}/ai-status')
    def ai_runtime_status(p:str,x=Depends(access)):
        db,s,a,c,ss=x;require_project(db,a,c,p)
        import httpx,tomllib
        options=tomllib.loads((s.code_dir/'config/ai.toml').read_text())
        if not options['gpu_enabled']:return {'ready':False,'reason':'SAMのGPU利用は無効です．'}
        try:
            r=httpx.get('http://127.0.0.1:8002/health',timeout=3,trust_env=False);r.raise_for_status();body=r.json()
            return {'ready':bool(body.get('ready')),'active':bool(body.get('active')),'research_busy':bool(body.get('research_busy')),'reason':body.get('reason','')}
        except Exception:return {'ready':False,'reason':'SAMサービスに接続できません．'}
    return app

def class_data(db,p):
    return [{'id':r['id'],'classes':[dict(c) for c in db.execute('SELECT value,name,color FROM classes WHERE project_id=? AND set_id=? ORDER BY value',(p,r['id']))]} for r in db.execute('SELECT * FROM class_sets WHERE project_id=? AND sealed=1 ORDER BY rowid',(p,))]
