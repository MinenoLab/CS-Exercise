"""確認済みスナップショットだけを入力とする再現可能なCPU出力ジョブ．"""
import json,os,shutil,tempfile,time,uuid,zipfile
from pathlib import Path
from PIL import Image
from .operations import transaction
from .access import require_project,Authority
from .annotations import _RevisionStore
from .media import frame_path,mappings,inside
from .auth import audit

FORMATS={'png','xany','yolo','coco'}
def request_export(db,a,c,p,versions,fmt,allow_lossy=False):
    with transaction(db):
        require_project(db,a,c,p,'export')
        if fmt not in FORMATS or type(allow_lossy) is not bool or not isinstance(versions,list) or not versions or len(set(versions))!=len(versions):raise ValueError('出力条件が不正です．')
        for version in versions:
            if not db.execute('SELECT 1 FROM approved_versions WHERE id=? AND project_id=?',(version,p)).fetchone():raise ValueError('確認済み版だけを出力できます．')
        identifier=uuid.uuid4().hex;db.execute("INSERT INTO export_jobs(id,project_id,user_id,versions,format,allow_lossy,state,created) VALUES(?,?,?,?,?,?,'queued',?)",(identifier,p,c.user_id,json.dumps(sorted(versions)),fmt,int(allow_lossy),time.time()));audit(db,c.user_id,'export_enqueue',identifier);return identifier

def png16(path,mask):
    im=Image.new('I',(mask.width,mask.height));im.putdata(mask.classes);im.convert("I;16").save(path)
    with Image.open(path) as check:
        if tuple(check.get_flattened_data())!=mask.classes:raise ValueError('PNGマスク往復検証に失敗しました．')

def polygonize(mask,definitions):
    import cv2,numpy as np
    raw=np.array(mask.classes,dtype=np.uint16).reshape(mask.height,mask.width);shapes=[];differences={}
    for value in sorted(set(mask.classes)-{0}):
        binary=(raw==value).astype('uint8');contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);restored=np.zeros_like(binary)
        for contour in contours:
            if len(contour)<3:continue
            points=contour.reshape(-1,2).tolist();shapes.append(dict(label=definitions[value],points=points,group_id=None,shape_type='polygon',flags={}))
            cv2.fillPoly(restored,[contour],1)
        differences[str(value)]=int(np.count_nonzero(binary!=restored))
    return shapes,differences

def write_package(db,s,job,output,progress=lambda x:None):
    repo=_RevisionStore(db,s);manifest=[];warnings=[];category_defs={};coco_images=[];coco_annotations=[];yolo_map=None;count=0
    (output/'images').mkdir();(output/'masks').mkdir()
    if job['format']=='xany':(output/'labels').mkdir()
    if job['format']=='yolo':(output/'semantic_masks').mkdir()
    if job['format']=='coco':(output/'panoptic').mkdir()
    versions=[]
    for vid in json.loads(job['versions']):
        version=db.execute('SELECT * FROM approved_versions WHERE id=? AND project_id=?',(vid,job['project_id'])).fetchone()
        if not version:raise ValueError('確認済み版がありません．')
        versions.append((version,json.loads(version['snapshot'])))
    total=sum(len(rows) for _,rows in versions)
    for version,rows in versions:
        p=version['project_id'];mid=version['media_id'];mapping=mappings(db,p,mid)
        for record in rows:
            n=record['frame_index'];mask,row=repo.read(p,mid+':'+str(n),record['revision_id'])
            if 65534 in mask.classes:raise ValueError('未判定領域を含むため出力を拒否しました．')
            definitions={r['value']:r['name'] for r in db.execute('SELECT * FROM classes WHERE project_id=? AND set_id=?',(p,record['class_set']))};definitions.update({0:'background',65535:'ignore'})
            for k,v in definitions.items():
                if k in category_defs and category_defs[k]!=v:raise ValueError('クラスIDの意味が異なる版は同一パッケージに混在できません．')
                category_defs[k]=v
            stem=version['id']+'_'+mid+f'_frame_{n:08d}';image_name=stem+'.png'
            shutil.copyfile(frame_path(db,s,p,mid,n),output/'images'/image_name)
            png16(output/'masks'/image_name,mask)
            original=db.execute('SELECT name,sha256 FROM media_catalog WHERE project_id=? AND media_id=?',(p,mapping[n]['source_media'])).fetchone()
            item=dict(image='images/'+image_name,mask='masks/'+image_name,approved_version=version['id'],media_version=mid,frame_index=n,revision=record['revision_id'],class_set=record['class_set'],source=mapping[n],no_target=bool(record['no_target']),split_group=original['sha256'],source_name=original['name'],source_sha256=original['sha256'])
            if job['format']=='xany':
                shapes,diff=polygonize(mask,definitions);item['polygon_pixel_difference']=diff
                if any(diff.values()):
                    warnings.append({'sample':stem,'pixel_difference':diff})
                    if not job['allow_lossy']:raise ValueError('ポリゴン変換差: '+json.dumps(diff)+'．PNGを使用するか，損失を明示許可してください．')
                (output/'labels'/(stem+'.json')).write_text(json.dumps(dict(version='5.0.0',flags={},shapes=shapes,imagePath='../images/'+image_name,imageData=None,imageHeight=mask.height,imageWidth=mask.width),ensure_ascii=False))
            if job['format']=='yolo':
                ids=sorted(set(definitions)-{65535})
                if len(ids)>255:raise ValueError('YOLO semantic PNGは背景を含む255クラス以内です．')
                current={v:i for i,v in enumerate(ids)}
                if yolo_map is not None and yolo_map!=current:raise ValueError('YOLO出力のクラス集合が異なります．版を分けてください．')
                shutil.copyfile(output/'masks'/image_name,output/'semantic_masks'/image_name)
                yolo_map=current;im=Image.new('L',(mask.width,mask.height));im.putdata([255 if v==65535 else current[v] for v in mask.classes]);im.save(output/'masks'/image_name)
            if job['format']=='coco':
                im=Image.new('RGB',(mask.width,mask.height));im.putdata([(0,0,0) if v==65535 else ((v+1)&255,((v+1)>>8)&255,((v+1)>>16)&255) for v in mask.classes]);im.save(output/'panoptic'/image_name)
                segments=[]
                for value in sorted(set(mask.classes)-{65535}):
                    coords=[(i%mask.width,i//mask.width) for i,v in enumerate(mask.classes) if v==value];xs,ys=zip(*coords)
                    segments.append(dict(id=value+1,category_id=value,area=len(coords),bbox=[min(xs),min(ys),max(xs)-min(xs)+1,max(ys)-min(ys)+1],iscrowd=0))
                coco_images.append(dict(id=count+1,width=mask.width,height=mask.height,file_name='images/'+image_name));coco_annotations.append(dict(image_id=count+1,file_name=image_name,segments_info=segments))
            manifest.append(item);count+=1;progress(count/total)
    if job['format']=='yolo':
        names={str(i):category_defs[v] for v,i in yolo_map.items()};(output/'dataset.yaml').write_text('path: .\nmasks_dir: masks\nnames: '+json.dumps(names,ensure_ascii=False)+'\n# train/val/testは外部分割スクリプトで設定してください．\n')
        (output/'yolo_mapping.json').write_text(json.dumps({'task':'semantic','source_to_training':yolo_map,'ignore':255,'split':None},indent=2))
    if job['format']=='coco':(output/'panoptic.json').write_text(json.dumps(dict(images=coco_images,annotations=coco_annotations,categories=[dict(id=k,name=v,isthing=0,color=[k&255,(k>>8)&255,0]) for k,v in sorted(category_defs.items()) if k!=65535]),ensure_ascii=False))
    report=dict(format=job['format'],count=count,versions=json.loads(job['versions']),warnings=warnings,undecided_policy='reject',background=0,ignore=65535,conversion_version=1,task='semantic' if job['format']!='coco' else 'panoptic-all-stuff',split=None)
    (output/'classes.json').write_text(json.dumps(category_defs,ensure_ascii=False,indent=2));(output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));(output/'conversion_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (output/'README.txt').write_text('PNGはクラスIDそのもの（YOLO選択時のみ連続IDへ明示変換）．未判定は拒否．COCOは全クラスstuffで個体正解ではない．ignoreはpanopticでvoid，正式マスクに保持．YOLOはUltralytics semantic PNG対応版専用，instance polygon TXTではない．分割は外部スクリプトで元媒体split_groupを使用する．X-AnyLabelingポリゴン差分はOpenCVラスタ規則で検証し実アプリの描画差は別途評価が必要．\n')
    return report

def export_once(config):
    from .database import database
    from .recovery import recover_exports,identity
    with database(config) as (db,s):
        with transaction(db):
            recover_exports(db)
            if db.execute("SELECT 1 FROM export_jobs WHERE state='running'").fetchone():return False
            job=db.execute("SELECT * FROM export_jobs WHERE state='queued' ORDER BY created LIMIT 1").fetchone()
            if not job:return False
            job=dict(job);token='export:'+job['id'];db.execute('INSERT OR REPLACE INTO worker_owners VALUES(?,?,?,?,?)',(token,*identity()));db.execute("UPDATE export_jobs SET state='running' WHERE id=?",(job['id'],))
        a=Authority();c=a._issue_after_authentication(job['user_id']);destination=inside(s.data_dir,'exports');destination.mkdir(exist_ok=True)
        try:
            require_project(db,a,c,job['project_id'],'export')
            with tempfile.TemporaryDirectory(dir=destination) as temp:
                folder=Path(temp)/'package';folder.mkdir()
                def progress(value):db.execute('UPDATE export_jobs SET progress=? WHERE id=?',(value,job['id']))
                report=write_package(db,s,job,folder,progress)
                artifact=destination/(job['id']+'.zip');staging=Path(temp)/'package.zip'
                with zipfile.ZipFile(staging,'w',zipfile.ZIP_DEFLATED) as archive:
                    for f in sorted(folder.rglob('*')):
                        if f.is_file():
                            info=zipfile.ZipInfo(str(f.relative_to(folder)),date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(info,f.read_bytes())
                with zipfile.ZipFile(staging) as archive:
                    if archive.testzip() is not None:raise ValueError('ZIP検証に失敗しました．')
                with staging.open('rb') as file:os.fsync(file.fileno())
                with transaction(db):
                    require_project(db,a,c,job['project_id'],'export');os.replace(staging,artifact);db.execute("UPDATE export_jobs SET state='completed',progress=1,artifact=?,report=?,finished=? WHERE id=?",(str(artifact.relative_to(s.data_dir)),json.dumps(report),time.time(),job['id']))
        except Exception as exc:db.execute("UPDATE export_jobs SET state='failed',error=?,finished=? WHERE id=?",(str(exc)[:1000],time.time(),job['id']))
        return True
