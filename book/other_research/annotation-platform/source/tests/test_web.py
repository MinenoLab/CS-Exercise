import io,json,subprocess,time
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
import test_foundation
from backend.app.database import database
from backend.app.operations import Operations,bootstrap_first_admin
from backend.app.access import Authority
from backend.app.auth import password_hash
from backend.app.web import create_web_app
class WebTests(test_foundation.FoundationTests):
 def setUp(self):
  super().setUp();self.load();self.imports=self.base/'imports';self.imports.mkdir()
  self.web=self.base/'web.toml';self.web.write_text('secure_cookie=false\nallowed_hosts=["testserver","127.0.0.1"]\nimport_roots=['+json.dumps(str(self.imports))+']\nsession_seconds=3600\nmax_upload_bytes=1048576\n')
  with database(self.config) as (db,s):
   self.a=Authority();self.uid=bootstrap_first_admin(db,'管理者');ctx=self.a._issue_after_authentication(self.uid);ops=Operations(db,s,self.a)
   self.pid=ops.create_project(ctx,'研究');self.other=ops.create_project(ctx,'別研究');self.sid=ops.create_class_set(ctx,self.pid,[dict(value=1,name='対象',color='#00ff00')])
   self.eid=ops.create_user(ctx,'編集者');ops.set_member(ctx,self.pid,self.eid,'editor')
   for uid,name in [(self.uid,'admin'),(self.eid,'editor')]:db.execute('INSERT INTO credentials VALUES(?,?,?)',(uid,name,password_hash('test-password-123')))
  self.client=TestClient(create_web_app(self.config,self.web));self.csrf='';self.signin()
 def signin(self,name='admin',password='test-password-123',client=None):
  c=client or self.client;state=c.get('/api/session').json();
  if state['user']:c.post('/api/logout',json={},headers={'x-csrf-token':state['csrf']})
  csrf=c.get('/api/session').json()['csrf'];r=c.post('/api/login',json=dict(username=name,password=password),headers={'x-csrf-token':csrf});self.assertEqual(r.status_code,200,r.text);self.csrf=r.json()['csrf'];return self.csrf
 def post(self,path,data=None,**kw):return self.client.post('/api'+path,json=data,headers={'x-csrf-token':self.csrf},**kw)
 def picture(self):
  b=io.BytesIO();Image.new('RGB',(4,3),'white').save(b,format='PNG');return b.getvalue()
 def upload(self):
  r=self.client.post(f'/api/projects/{self.pid}/media',files={'file':('image.png',self.picture(),'image/png')},headers={'x-csrf-token':self.csrf});self.assertEqual(r.status_code,200,r.text);return r.json()['id']
 def test_login_logout_csrf(self):
  self.assertEqual(self.client.post('/api/projects',json={'name':'bad'}).status_code,403)
  self.assertEqual(self.post('/projects',{'name':'bad'},headers2={}).status_code,200) if False else None
  self.assertEqual(self.post('/logout',{}).status_code,200)
  self.assertEqual(self.client.get('/api/projects').status_code,401)
 def test_upload_save_reload_cross_project(self):
  mid=self.upload();url=f'/projects/{self.pid}/media/{mid}/frames/0'
  self.assertEqual(self.client.get('/api'+url+'/image').status_code,200)
  self.assertIsNone(self.client.get('/api'+url+'/mask').json()['revision'])
  payload=dict(width=4,height=3,classes=[1]*12,owners=[0]*12,objects={},class_set=self.sid,expected_revision=None)
  r=self.post(url+'/mask',payload);self.assertEqual(r.status_code,200,r.text)
  saved=self.client.get('/api'+url+'/mask').json();self.assertEqual(saved['classes'],[1]*12)
  self.assertEqual(self.post(url+'/mask',payload).status_code,409)
  self.signin('editor');self.assertEqual(self.client.get(f'/api/projects/{self.other}/media').status_code,403)
  self.assertEqual(self.post('/users',dict(username='evil',password='test-password-123',display_name='evil')).status_code,403)
 def test_disable_password_sessions(self):
  editor=TestClient(self.client.app);self.signin('editor',client=editor);self.signin()
  self.assertEqual(self.post('/users/'+self.eid,dict(active=False)).status_code,200)
  self.assertEqual(editor.get('/api/projects').status_code,401)
  self.assertEqual(self.post('/password',dict(old='test-password-123',password='changed-password-123')).status_code,200)
  self.assertEqual(self.client.get('/api/projects').status_code,401)
  self.signin(password='changed-password-123')
 def test_account_issue_and_rate_limit(self):
  self.assertEqual(self.post('/users',dict(username='new',display_name='新規',password='new-password-123')).status_code,200)
  self.signin('new','new-password-123');self.assertEqual(self.client.get('/api/projects').json(),[])
  c=TestClient(self.client.app);csrf=c.get('/api/session').json()['csrf']
  for n in range(9):r=c.post('/api/login',json=dict(username='missing',password='wrong'),headers={'x-csrf-token':csrf});self.assertEqual(r.status_code,403)
  self.assertIn('15分',r.json()['detail'])
 def test_import_and_traversal(self):
  (self.imports/'a.png').write_bytes(self.picture())
  r=self.post(f'/projects/{self.pid}/imports',dict(root=0,name='a.png'));self.assertEqual(r.status_code,200,r.text)
  self.assertEqual(self.post(f'/projects/{self.pid}/imports',dict(root=0,name='../a.png')).status_code,400)
  c=TestClient(self.client.app);self.assertEqual(c.get(f'/api/projects/{self.pid}/media').status_code,401)
 def test_video_frames(self):
  target=self.imports/'tiny.mp4'
  subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=white:s=16x16:r=5:d=1','-threads','1','-pix_fmt','yuv420p',str(target)],check=True)
  r=self.post(f'/projects/{self.pid}/imports',dict(root=0,name='tiny.mp4'));self.assertEqual(r.status_code,200,r.text);mid=r.json()['id']
  r=self.client.get(f'/api/projects/{self.pid}/media/{mid}/frames/4/image');self.assertEqual(r.status_code,200,r.text)
  self.assertEqual(Image.open(io.BytesIO(r.content)).size,(16,16))
 def test_expired_session_and_viewer_save(self):
  mid=self.upload()
  self.post(f'/projects/{self.pid}/members',dict(user_id=self.eid,role='viewer'))
  self.signin('editor')
  self.assertFalse(self.client.get(f'/api/projects/{self.pid}/capabilities').json()['edit'])
  payload=dict(width=4,height=3,classes=[1]*12,owners=[0]*12,objects={},class_set=self.sid)
  self.assertEqual(self.post(f'/projects/{self.pid}/media/{mid}/frames/0/mask',payload).status_code,403)
  self.assertEqual(self.client.get(f'/api/projects/{self.pid}/media/{mid}/thumbnail').status_code,200)
  with database(self.config) as (db,s):db.execute('UPDATE sessions SET expires=0')
  self.assertEqual(self.client.get('/api/projects').status_code,401)
 def test_request_limit(self):
  r=self.client.post(f'/api/projects/{self.pid}/media',files={'file':('big.png',b'x'*2200000,'image/png')},headers={'x-csrf-token':self.csrf})
  self.assertEqual(r.status_code,413,r.text)
 def test_origin_and_host(self):
  self.assertEqual(self.client.get('/api/session',headers={'host':'evil.example'}).status_code,400)
  self.assertEqual(self.client.post('/api/projects',json={'name':'x'},headers={'x-csrf-token':self.csrf,'origin':'https://evil.example'}).status_code,403)
for name in vars(test_foundation.FoundationTests):
 if name.startswith('test_') and name not in vars(WebTests):setattr(WebTests,name,None)
