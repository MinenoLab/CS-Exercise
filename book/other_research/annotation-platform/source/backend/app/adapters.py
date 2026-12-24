"""モデル固有処理．Web/保存層から独立し，torchはWebへ読み込まない．"""
from PIL import Image,ImageDraw
from .masks import SemanticMask

class MockAdapter:
    name='mock'
    def predict(self,paths,request,job,check):
        # 同じ点の周囲を各フレームに描く機能試験用．実際のSAM/追跡ではない．
        for path in paths:
            check();w,h=request['width'],request['height'];im=Image.new('L',(w,h));draw=ImageDraw.Draw(im);r=max(1,min(w,h)//12)
            for x,y,label in sorted(request['points'],key=lambda p:-p[2]):draw.ellipse((x-r,y-r,x+r,y+r),fill=label)
            pixels=tuple(im.tobytes());yield SemanticMask(w,h,tuple(job['class_value'] if v else 0 for v in pixels),tuple(job['object_id'] if v else 0 for v in pixels))

class Sam3Adapter:
    """専用X-AnyLabeling互換SAM3サーバーへ接続．既存8000は使用禁止．"""
    name='sam3'
    def __init__(self,url,approved=False):
        from urllib.parse import urlsplit
        p=urlsplit(url)
        if not approved or p.scheme!='http' or p.hostname!='127.0.0.1' or p.port!=8002 or p.path not in ('','/') or p.query or p.fragment or p.username:raise ValueError('GPU割当承認と専用127.0.0.1:8002が必要です．')
        self.url=url
    def predict(self,paths,request,job,check):
        import base64,time,httpx
        if len(paths)>96:raise ValueError('実SAM3は1ジョブ最大96フレームです．')
        model='segment_anything_3_video';session=None
        with httpx.Client(base_url=self.url,timeout=120,trust_env=False) as client:
            def call(path,data=None):
                response=client.get(path) if data is None else client.post(path,json=data)
                response.raise_for_status();body=response.json()
                if not body.get('success'):raise ValueError('SAM3推論サービスが失敗しました．')
                return body['data']
            try:
                check();session=call('/v1/video/init',{'model':model,'frames':[base64.b64encode(p.read_bytes()).decode() for p in paths],'start_frame_index':0})['session_id']
                w,h=request['width'],request['height'];result=call('/v1/video/prompt',{'model':model,'session_id':session,'frame_index':0,'obj_id':job['object_id'],'points':[[x/w,y/h] for x,y,l in request['points']],'point_labels':[l for x,y,l in request['points']],'params':{'show_masks':True,'show_boxes':False}});outputs={'0':result}
                if len(paths)>1:
                    task=call('/v1/video/propagate',{'model':model,'session_id':session,'start_frame':0})['task_id'];deadline=time.monotonic()+1800
                    while True:
                        check();state=call('/v1/video/status/'+task)
                        if state['status']=='completed':outputs.update(state.get('results',{}));break
                        if state['status'] in ('failed','cancelled') or time.monotonic()>deadline:raise ValueError('SAM3追跡が失敗または時間切れです．')
                        time.sleep(.2)
                for i in range(len(paths)):
                    check()
                    if str(i) not in outputs:raise ValueError('SAM3のフレーム出力が不足しています．')
                    im=Image.new('L',(w,h));draw=ImageDraw.Draw(im)
                    for shape in outputs[str(i)].get('masks',[]):
                        if shape.get('shape_type')!='polygon':raise ValueError('未対応のSAM3マスク形式です．')
                        draw.polygon([tuple(v) for v in shape['points']],fill=1)
                    values=tuple(im.tobytes());yield SemanticMask(w,h,tuple(job['class_value'] if v else 0 for v in values),tuple(job['object_id'] if v else 0 for v in values))
            finally:
                if session:
                    try:client.post('/v1/video/cleanup/'+session,params={'model':model})
                    except Exception:pass

class Sam3LocalAdapter(Sam3Adapter):
    """独立サービスのPNGバイナリマスクを使い，穴・細線をポリゴン化で失わない．"""
    def __init__(self,url,approved,token_file):
        super().__init__(url,approved)
        from .settings import safe_path
        self.token=safe_path(str(token_file)).read_text().strip()
    def predict(self,paths,request,job,check):
        import base64,time,io,httpx
        jid=None
        if len(paths)>96:raise ValueError('SAM3は1ジョブ最大96フレームです．')
        with httpx.Client(base_url=self.url,headers={'Authorization':'Bearer '+self.token},timeout=httpx.Timeout(120,connect=5),trust_env=False) as client:
            try:
                check();r=client.post('/jobs',json=dict(frames=[base64.b64encode(p.read_bytes()).decode() for p in paths],points=request['points'],object_id=job['object_id']));r.raise_for_status();jid=r.json()['id'];done=0;deadline=time.monotonic()+1800
                while done<len(paths):
                    check();r=client.get('/jobs/'+jid);r.raise_for_status();state=r.json()
                    if state['state']=='failed':raise ValueError('SAM3: '+state.get('error','推論失敗')+' '+state.get('log_tail','')[-1200:])
                    while done in state.get('frames',[]):
                        check();r=client.get(f'/jobs/{jid}/frames/{done}');r.raise_for_status()
                        with Image.open(io.BytesIO(r.content)) as im:
                            if im.size!=(request['width'],request['height']):raise ValueError('候補の寸法が一致しません．')
                            values=im.convert('L').tobytes()
                        yield SemanticMask(request['width'],request['height'],tuple(job['class_value'] if v else 0 for v in values),tuple(job['object_id'] if v else 0 for v in values));done+=1
                    if state['state']=='completed' and done<len(paths):raise ValueError('SAMの出力が不足しています．')
                    if time.monotonic()>deadline:raise ValueError('SAMが時間切れになりました．')
                    if done<len(paths):time.sleep(.25)
            finally:
                if jid:
                    try:client.delete('/jobs/'+jid,timeout=20).raise_for_status()
                    except Exception:pass
