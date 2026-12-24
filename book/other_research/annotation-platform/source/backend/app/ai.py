"""プロジェクト認可付きAIキュー．候補生成ではRevisionを変更しない．"""
import json,secrets,time,uuid,hashlib
from .operations import transaction
from .access import require_project,_write_grant,AccessDenied,Authority
from .annotations import _RevisionStore,ConflictError
from .masks import SemanticMask
from .media import mappings,frame_path
from .auth import audit

class Cancelled(Exception):pass

def get_job(db,a,c,p,jid,edit=False):
    require_project(db,a,c,p,'edit' if edit else 'view')
    row=db.execute('SELECT * FROM ai_jobs WHERE id=? AND project_id=?',(jid,p)).fetchone()
    if not row:raise KeyError('ジョブがありません．')
    if edit and row['user_id']!=c.user_id:raise AccessDenied('ジョブの作成者だけが操作できます．')
    return row

def _check_seed_revision(db,project,media,start,class_set,revision):
    if not isinstance(revision,str) or not revision:raise ValueError('追跡元の確定Revisionが不正です．')
    row=db.execute('SELECT h.revision_id,r.class_set FROM heads h JOIN revisions r ON r.project_id=h.project_id AND r.id=h.revision_id WHERE h.project_id=? AND h.frame_id=?',(project,media+':'+str(start))).fetchone()
    if not row or row['revision_id']!=revision or row['class_set']!=class_set:raise ConflictError('追跡元が変更されています．元のフレームで輪郭を確認し，ラベルを確定し直してください．')

def enqueue(db,s,a,c,p,d):
    with transaction(db):
        user=require_project(db,a,c,p,'edit');mid=d['media_id'];rows=mappings(db,p,mid)
        start=d['start'];end=d.get('end',start);step=d.get('step',1)
        if any(type(v) is not int for v in (start,end,step)) or not 0<=start<=end<len(rows) or not 1<=step<=1000:raise ValueError('追跡範囲・間隔が不正です．')
        # 最初の不連続境界の直前で停止．
        stop=next((r['frame_index']-1 for r in rows[start+1:end+1] if r['segment']!=rows[start]['segment']),end)
        indices=list(range(start,stop+1,step))
        if len(indices)>500:raise ValueError('1ジョブ最大500フレームです．間隔を広げてください．')
        sid=d['class_set'];value=d['class_value'];model=d.get('model','mock')
        if model not in ('mock','sam3'):raise ValueError('未知のモデルです．')
        if not db.execute('SELECT 1 FROM classes c JOIN class_sets s ON s.project_id=c.project_id AND s.id=c.set_id WHERE c.project_id=? AND c.set_id=? AND c.value=? AND s.sealed=1',(p,sid,value)).fetchone():raise ValueError('確定したクラスを指定してください．')
        if 'seed_revision' in d:_check_seed_revision(db,p,mid,start,sid,d['seed_revision'])
        info=db.execute('SELECT * FROM media_catalog WHERE project_id=? AND media_id=?',(p,mid)).fetchone()
        points=d['points']
        if not isinstance(points,list) or not 1<=len(points)<=100:raise ValueError('正例点を指定してください．')
        for point in points:
            if not isinstance(point,list) or len(point)!=3:raise ValueError('指定点が不正です．')
            x,y,label=point
            if type(x) not in (int,float) or type(y) not in (int,float) or not 0<=x<info['width'] or not 0<=y<info['height'] or type(label) is not int or label not in (0,1):raise ValueError('指定点が画像外または不正です．')
        if not any(t[2] for t in points):raise ValueError('正例点が必要です．')
        obj=d.get('object_id')
        if obj is None:obj=db.execute('SELECT coalesce(max(id),0)+1 FROM objects WHERE project_id=? AND media_id=?',(p,mid)).fetchone()[0];db.execute('INSERT INTO objects VALUES(?,?,?,?)',(p,mid,obj,value))
        elif type(obj) is not int or not db.execute('SELECT 1 FROM objects WHERE project_id=? AND media_id=? AND id=? AND class_value=?',(p,mid,obj,value)).fetchone():raise ValueError('個体IDとクラスが一致しません．')
        parents={}
        for n in indices:
            fid=mid+':'+str(n)
            if db.execute('SELECT 1 FROM frame_edit_guards WHERE project_id=? AND frame_id=? AND protected=1',(p,fid)).fetchone():raise AccessDenied('保護されたフレームがあります．')
            r=db.execute('SELECT revision_id FROM heads WHERE project_id=? AND frame_id=?',(p,fid)).fetchone();parents[str(n)]=r[0] if r else None
        request=dict(indices=indices,points=points,parents=parents,source_sha256=info['sha256'],mapping=[rows[i] for i in indices],width=info['width'],height=info['height'],requested_end=end,actual_end=stop)
        if 'seed_revision' in d:request['seed_revision']=d['seed_revision']
        jid=uuid.uuid4().hex
        db.execute('INSERT INTO ai_jobs(id,project_id,user_id,media_id,class_set,class_value,object_id,model,request_json,state,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)',(jid,p,c.user_id,mid,sid,value,obj,model,json.dumps(request), 'queued',time.time()))
        audit(db,user['id'],'ai_enqueue',jid);return jid

def cancel(db,a,c,p,jid):
    with transaction(db):
        job=get_job(db,a,c,p,jid,True)
        if job['state'] in ('queued','completed'):state='cancelled'
        elif job['state']=='running':state='cancel_requested'
        else:return
        db.execute('UPDATE ai_jobs SET state=? WHERE id=?',(state,jid));audit(db,c.user_id,'ai_cancel',jid)

def decode_candidate(repo,row):
    payload=repo.blob_path(row['mask_hash']).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=row['mask_hash']:raise ValueError('候補ファイルが破損しています．')
    return SemanticMask.decode(payload)

def apply(db,s,a,c,p,jid,frames):
    repo=_RevisionStore(db,s);prepared=[]
    with transaction(db,False):
        job=get_job(db,a,c,p,jid,True)
        if job['state']!='completed':raise ConflictError('完了したジョブだけ適用できます．')
        request=json.loads(job['request_json'])
        if 'seed_revision' in request:_check_seed_revision(db,p,job['media_id'],request['indices'][0],job['class_set'],request['seed_revision'])
        if not isinstance(frames,list) or not frames or len(set(frames))!=len(frames) or any(type(n) is not int for n in frames):raise ValueError('適用フレームが不正です．')
        for n in frames:
            candidate=db.execute('SELECT * FROM ai_candidates WHERE job_id=? AND frame_index=?',(jid,n)).fetchone()
            if not candidate or candidate['state']!='pending':raise ConflictError('候補は適用済みまたは破棄済みです．')
            mask=decode_candidate(repo,candidate);parent=candidate['parent_revision'];fid=job['media_id']+':'+str(n)
            if parent:
                base,row=repo.read(p,fid,parent);objects={int(k):v for k,v in json.loads(row['objects_json']).items()}
                if row['class_set']!=job['class_set']:raise ConflictError('クラス定義版が異なります．')
            else:base=SemanticMask(mask.width,mask.height,(0,)*len(mask.classes),(0,)*len(mask.classes));objects={}
            # 非背景を黙って上書きしない．新規背景だけへ追加する保守的な統合．
            cls=tuple(incoming if old==0 else old for old,incoming in zip(base.classes,mask.classes))
            owner=tuple(new if old==0 else existing for old,existing,new in zip(base.classes,base.owners,mask.owners))
            objects[job['object_id']]=job['class_value'];merged=SemanticMask(mask.width,mask.height,cls,owner)
            prepared.append((n,fid,parent,merged,objects))
    prepared=[(*item,repo.prepare(item[3],item[4],{'ai_job':jid})) for item in prepared]
    with transaction(db):
        job=get_job(db,a,c,p,jid,True)
        if job['state']!='completed':raise ConflictError('ジョブは失効しています．')
        request=json.loads(job['request_json'])
        if 'seed_revision' in request:_check_seed_revision(db,p,job['media_id'],request['indices'][0],job['class_set'],request['seed_revision'])
        results={}
        for n,fid,parent,mask,objects,prep in prepared:
            candidate=db.execute('SELECT state FROM ai_candidates WHERE job_id=? AND frame_index=?',(jid,n)).fetchone()
            if not candidate or candidate[0]!='pending':raise ConflictError('候補は適用済みまたは破棄済みです．')
            with _write_grant(db,a,c,p,fid) as grant:rid=repo.save(p,fid,job['class_set'],mask,objects,grant,parent,{'ai_job':jid},prepared=prep)
            db.execute("UPDATE ai_candidates SET state='applied',applied_revision=? WHERE job_id=? AND frame_index=?",(rid,jid,n));results[n]=rid
        audit(db,c.user_id,'ai_apply',jid)
        return results

def discard(db,a,c,p,jid,frames):
    with transaction(db):
        get_job(db,a,c,p,jid,True)
        for n in frames:db.execute("UPDATE ai_candidates SET state='discarded' WHERE job_id=? AND frame_index=? AND state='pending'",(jid,n))
        audit(db,c.user_id,'ai_discard',jid)

def delete_object(ops,c,p,mid,n,obj,parent):
    fid=mid+':'+str(n)
    mask,row=ops.read(c,p,fid,parent)
    # 所属が別個体へ変わった画素や所属0の手修正画素は消さない．
    cls=tuple(0 if o==obj else v for v,o in zip(mask.classes,mask.owners));owners=tuple(0 if o==obj else o for o in mask.owners)
    objects={int(k):v for k,v in json.loads(row['objects_json']).items()}
    return ops.save(c,p,fid,row['class_set'],SemanticMask(mask.width,mask.height,cls,owners),objects,parent,{'delete_object':obj})

def run_once(config,adapter):
    from .database import database
    token=secrets.token_hex(16)
    with database(config) as (db,s):
        with transaction(db):
            from .recovery import recover_ai,identity
            recover_ai(db)
            if db.execute("SELECT 1 FROM ai_jobs WHERE state IN ('running','cancel_requested')").fetchone():return False
            job=db.execute("SELECT * FROM ai_jobs WHERE state='queued' AND model=? ORDER BY created,id LIMIT 1",(adapter.name,)).fetchone()
            if not job:return False
            db.execute('INSERT INTO worker_owners VALUES(?,?,?,?,?)',(token,*identity()))
            job=dict(job);db.execute("UPDATE ai_jobs SET state='running',worker_token=?,started=? WHERE id=?",(token,time.time(),job['id']))
        request=json.loads(job['request_json']);a=Authority();c=a._issue_after_authentication(job['user_id']);repo=_RevisionStore(db,s)
        def check():
            row=db.execute('SELECT state,worker_token FROM ai_jobs WHERE id=?',(job['id'],)).fetchone()
            if row['state']!='running' or row['worker_token']!=token:raise Cancelled()
            require_project(db,a,c,job['project_id'],'edit')
        try:
            check()
            paths=[frame_path(db,s,job['project_id'],job['media_id'],n) for n in request['indices']]
            for offset,mask in enumerate(adapter.predict(paths,request,job,check)):
                check()
                if offset>=len(request['indices']):raise ValueError('モデル出力の数が多すぎます．')
                mask.validate_catalog({job['class_value']},{job['object_id']:job['class_value']})
                if (mask.width,mask.height)!=(request['width'],request['height']):raise ValueError('候補寸法が一致しません．')
                digest=repo._put(mask.encode());n=request['indices'][offset]
                with transaction(db):
                    check();db.execute('INSERT INTO ai_candidates(job_id,frame_index,parent_revision,mask_hash) VALUES(?,?,?,?)',(job['id'],n,request['parents'][str(n)],digest));db.execute('UPDATE ai_jobs SET progress=? WHERE id=?',((offset+1)/len(paths),job['id']))
            with transaction(db):
                check()
                if db.execute('SELECT count(*) FROM ai_candidates WHERE job_id=?',(job['id'],)).fetchone()[0]!=len(paths):raise ValueError('モデル出力の数が一致しません．')
                db.execute("UPDATE ai_jobs SET state='completed',progress=1,finished=? WHERE id=?",(time.time(),job['id']))
        except BaseException as exc:
            with transaction(db):
                db.execute('UPDATE ai_jobs SET state=?,error=?,finished=? WHERE id=? AND worker_token=?',('cancelled' if isinstance(exc,Cancelled) else 'failed',str(exc)[:500],time.time(),job['id'],token))
        return True
