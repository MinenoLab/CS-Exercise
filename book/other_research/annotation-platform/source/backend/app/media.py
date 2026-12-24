"""元媒体を不変コピーし，派生フレームを専用領域へ生成する．"""
import hashlib,json,os,subprocess,tempfile,uuid
from pathlib import Path
from threading import BoundedSemaphore
from PIL import Image,ImageOps
from .settings import safe_path
from .operations import transaction
from .access import require_project
from .auth import audit

MAX_PIXELS=32_000_000
Image.MAX_IMAGE_PIXELS=MAX_PIXELS

def inside(root,*parts):
    root=safe_path(str(root));path=safe_path(str(root.joinpath(*parts)))
    if not path.is_relative_to(root):raise ValueError('許可領域外です．')
    return path

def probe(path):
    try:
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im);w,h=im.size
        return 'image',w,h,1,1.0
    except (OSError,ValueError):pass
    out=subprocess.run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-format_whitelist','mov,matroska,webm,avi','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(path)],capture_output=True,check=True,timeout=120)
    s=json.loads(out.stdout)['streams'][0];a,b=map(int,s['avg_frame_rate'].split('/'));fps=a/b
    return 'video',int(s['width']),int(s['height']),int(s['nb_read_frames']),fps

def register(db,settings,authority,context,project,stream,name,limit):
    with transaction(db,False):require_project(db,authority,context,project,'edit')
    staging=inside(settings.data_dir,'staging');staging.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging) as temp:
        source=Path(temp)/'upload';digest=hashlib.sha256();size=0
        with source.open('wb') as f:
            while chunk:=stream.read(1024*1024):
                size+=len(chunk)
                if size>limit:raise ValueError('アップロード上限を超えています．')
                f.write(chunk);digest.update(chunk)
            f.flush();os.fsync(f.fileno())
        kind,w,h,count,fps=probe(source)
        if not 0<w*h<=MAX_PIXELS or not 1<=count<=100000 or not 0<fps<=1000:raise ValueError('寸法・フレーム数・fpsが対応範囲外です．')
        timings=frame_timestamps(source,count,fps) if kind=='video' else [0.0]
        mid=uuid.uuid4().hex;folder=inside(settings.data_dir,'originals',project);folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        dest=folder/mid
        with transaction(db):
            user=require_project(db,authority,context,project,'edit')
            os.link(source,dest);os.chmod(dest,0o400)
            try:
                db.execute('INSERT INTO media_versions VALUES(?,?,?,?)',(project,mid,kind,str(dest.relative_to(settings.data_dir))))
                db.execute('INSERT INTO media_catalog VALUES(?,?,?,?,?,?,?,?)',(project,mid,Path(name).name[:255],digest.hexdigest(),w,h,count,float(fps)))
                db.executemany('INSERT INTO frames VALUES(?,?,?,?,?,?)',((project,mid+':'+str(n),mid,n,w,h) for n in range(count)))
                db.executemany('INSERT INTO frame_sources VALUES(?,?,?,?,?,?,?,?)',((project,mid,n,mid,n,t,t,0) for n,t in enumerate(timings)))
                audit(db,user['id'],'media_register',project+'/'+mid)
            except BaseException:dest.unlink(missing_ok=True);raise
    return mid

def frame_path(db,settings,project,mid,index):
    mapped=db.execute('SELECT source_media,source_index FROM frame_sources WHERE project_id=? AND media_id=? AND frame_index=?',(project,mid,index)).fetchone()
    if mapped and mapped['source_media']!=mid:return frame_path(db,settings,project,mapped['source_media'],mapped['source_index'])
    row=db.execute('SELECT c.*,m.kind,m.source_key FROM media_catalog c JOIN media_versions m ON m.project_id=c.project_id AND m.id=c.media_id WHERE c.project_id=? AND c.media_id=?',(project,mid)).fetchone()
    if not row or not 0<=index<row['frame_count']:raise KeyError('フレームがありません．')
    dest=inside(settings.data_dir,'derived',project,mid,str(index)+'.png')
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        source=inside(settings.data_dir,row['source_key'])
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            output=Path(temp)/'frame.png'
            if row['kind']=='image':
                with Image.open(source) as im:ImageOps.exif_transpose(im).convert('RGB').save(output)
            else:
                subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-protocol_whitelist','file,pipe','-format_whitelist','mov,matroska,webm,avi','-noautorotate','-i',str(source),'-vf',f'select=eq(n\\,{index})','-fps_mode','passthrough','-frames:v','1','-threads','1',str(output)],capture_output=True,check=True,timeout=120)
            os.replace(output,dest)
    return dest


_thumbnail_slots = BoundedSemaphore(2)


def editor_thumbnail(db, settings, project, media, index):
    row = db.execute("""SELECT f.pts, f.source_index, f.source_media, v.source_key
        FROM frame_sources f JOIN media_versions v ON v.project_id=f.project_id AND v.id=f.source_media
        WHERE f.project_id=? AND f.media_id=? AND f.frame_index=? AND v.kind='video'""",
        (project, media, index)).fetchone()
    if not row:
        raise KeyError('フレームがありません．')
    original, number = row['source_media'], row['source_index']
    dest = inside(settings.data_dir, 'editor-thumbnails', project, original, f'{number}.jpg')
    with _thumbnail_slots:
        if dest.is_file():
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            output = Path(temp) / 'thumb.jpg'
            try:
                if row['pts'] is not None:
                    source = inside(settings.data_dir, row['source_key'])
                    subprocess.run(
                        ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1',
                         '-protocol_whitelist', 'file,pipe', '-format_whitelist', 'mov,matroska,webm,avi',
                         '-seek_timestamp', '1', '-ss', str(row['pts']), '-noautorotate', '-i', str(source),
                         '-map', '0:v:0', '-frames:v', '1', '-vf', 'scale=160:90:force_original_aspect_ratio=decrease',
                         '-threads', '1', '-q:v', '4', str(output)],
                        capture_output=True, check=True, timeout=30,
                    )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                output.unlink(missing_ok=True)
            if not output.is_file():
                with Image.open(frame_path(db, settings, project, original, number)) as image:
                    image.thumbnail((160, 90))
                    image.convert('RGB').save(output, 'JPEG', quality=82)
            output.replace(dest)
    return dest


def frame_timestamps(source,count,fps):
    out=subprocess.run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-format_whitelist','mov,matroska,webm,avi','-select_streams','v:0','-show_frames','-show_entries','frame=pts_time,best_effort_timestamp_time','-of','json',str(source)],capture_output=True,check=True,timeout=120)
    frames=json.loads(out.stdout)['frames']
    if len(frames)!=count:raise ValueError('フレーム数と時刻の対応が一致しません．')
    return [float(f.get('pts_time',f.get('best_effort_timestamp_time'))) if ('pts_time' in f or 'best_effort_timestamp_time' in f) else None for f in frames]

def mappings(db,p,mid):
    rows=[dict(r) for r in db.execute('SELECT * FROM frame_sources WHERE project_id=? AND media_id=? ORDER BY frame_index',(p,mid))]
    if rows:return rows
    info=db.execute('SELECT * FROM media_catalog WHERE project_id=? AND media_id=?',(p,mid)).fetchone()
    if not info:raise KeyError('媒体がありません．')
    # 旧媒体はPTS未取得を明示し，平均FPSを実測PTSと誤認させない．
    return [dict(project_id=p,media_id=mid,frame_index=i,source_media=mid,source_index=i,pts=None,timeline_time=i/info['fps'],segment=0) for i in range(info['frame_count'])]

def edit_media(db,settings,authority,context,p,mid,ranges,name):
    with transaction(db):
        user=require_project(db,authority,context,p,'edit')
        info=db.execute('SELECT c.*,m.kind,m.source_key FROM media_catalog c JOIN media_versions m ON m.project_id=c.project_id AND m.id=c.media_id WHERE c.project_id=? AND c.media_id=?',(p,mid)).fetchone()
        if not info or info['kind']!='video':raise ValueError('動画を選択してください．')
        from .reviews import editable
        editable(db,p,mid)
        source=mappings(db,p,mid)
        if not isinstance(ranges,list) or not 1<=len(ranges)<=100:raise ValueError('残す区間は1〜100個です．')
        selected=[];segment=0;time=0.0;last_end=-1
        for interval in ranges:
            if not isinstance(interval,list) or len(interval)!=2:raise ValueError('区間は開始・終了のフレーム番号です．')
            start,end=interval
            if type(start) is not int or type(end) is not int or not 0<=start<=end<len(source) or start<=last_end:raise ValueError('区間を重複なく元の順序で指定してください．')
            prev=None
            for i in range(start,end+1):
                row=source[i]
                if prev and (row['segment']!=prev['segment'] or row['source_index']!=prev['source_index']+1):segment+=1
                selected.append((row['source_media'],row['source_index'],row['pts'],time,segment))
                dt=(source[i+1]['pts']-row['pts']) if i+1<len(source) and row['pts'] is not None and source[i+1]['pts'] is not None and source[i+1]['segment']==row['segment'] else 1/info['fps']
                time+=max(.000001,dt);prev=row
            segment+=1;last_end=end
        new=uuid.uuid4().hex
        db.execute('INSERT INTO media_versions VALUES(?,?,?,?)',(p,new,'video',info['source_key']))
        db.execute('INSERT INTO media_catalog VALUES(?,?,?,?,?,?,?,?)',(p,new,str(name or info['name']+' 編集版')[:255],info['sha256'],info['width'],info['height'],len(selected),info['fps']))
        db.executemany('INSERT INTO frames VALUES(?,?,?,?,?,?)',((p,new+':'+str(i),new,i,info['width'],info['height']) for i in range(len(selected))))
        db.executemany('INSERT INTO frame_sources VALUES(?,?,?,?,?,?,?,?)',((p,new,i,*values) for i,values in enumerate(selected)))
        db.execute('INSERT INTO media_edits VALUES(?,?,?,?)',(p,new,mid,json.dumps(ranges)))
        audit(db,user['id'],'media_edit',p+'/'+new)
        return new
