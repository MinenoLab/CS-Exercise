"""クリック自動推論と確定後の伝播を一時DB・模擬モデルで検証する．GPU不使用．"""
import io,json,os,socket,subprocess,sys,threading,time
from pathlib import Path
from test_artifacts import artifact_dir
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'tests')]
from test_ai import AITests
from backend.app.web import create_web_app
from backend.app.operations import Operations
from backend.app.ai import run_once
from backend.app.adapters import MockAdapter
from backend.app.database import database
from PIL import Image
from playwright.sync_api import sync_playwright
from browser_test_helpers import use_mock_sam
import uvicorn

class Fixture(AITests):
 def picture(self):
  out=io.BytesIO();Image.new('RGB',(64,48),'#c5d7dd').save(out,format='PNG');return out.getvalue()

port=int(os.environ.get('UI_TEST_PORT','18082'))
with socket.socket() as probe:
 if probe.connect_ex(('127.0.0.1',port))==0:raise SystemExit('試験ポート使用中')
f=Fixture();f.setUp()
with database(f.config) as (db,s):
 f.sid=Operations(db,s,f.a).create_class_set(f.a._issue_after_authentication(f.uid),f.pid,[dict(value=1,name='対象',color='#00ff00'),dict(value=2,name='第2ラベル',color='#dd6633')])
video=f.imports/'workflow.mp4'
subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=white:s=64x48:r=10:d=1','-threads','1','-pix_fmt','yuv420p',str(video)],check=True)
r=f.post(f'/projects/{f.pid}/imports',dict(root=0,name=video.name));assert r.status_code==200,r.text;mid=r.json()['id']
server=uvicorn.Server(uvicorn.Config(create_web_app(f.config,f.web),host='127.0.0.1',port=port,log_level='error',proxy_headers=False));thread=threading.Thread(target=server.run);thread.start()
try:
 for _ in range(100):
  if server.started:break
  time.sleep(.05)
 with sync_playwright() as p:
  browser=p.chromium.launch(headless=True,executable_path=os.environ.get('CHROMIUM_EXECUTABLE'));page=browser.new_page(viewport={'width':1450,'height':950});errors=[];requests=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.on('request',lambda r:requests.append(r.post_data_json) if r.method=='POST' and r.url.endswith('/jobs') else None)
  use_mock_sam(page);page.goto(f'http://127.0.0.1:{port}');page.fill('#username','admin');page.fill('#password','test-password-123');page.click('#loginForm button');page.locator('#projects').wait_for(state='visible');page.get_by_role('button',name='開く',exact=True).first.click();page.locator('#mediaList .media-open').filter(has_text='image.png').click();page.wait_for_function('() => document.querySelector("#frameInfo").textContent.includes("元f")')
  page.click('#positiveTool')
  def click_point(x=30,y=24):
   box=page.locator('#canvas').bounding_box();scale=min(box['width']/64,box['height']/48);page.mouse.click(box['x']+(box['width']-64*scale)/2+x*scale,box['y']+(box['height']-48*scale)/2+y*scale)
  def counts():
   with database(f.config) as (db,s):return db.execute('SELECT count(*) FROM ai_jobs').fetchone()[0]
  def queued():page.wait_for_function('() => document.querySelector("#jobState").textContent.includes("推論待ち")')

  def loader(text):
   assert page.locator('#samBusy').is_visible();assert text in page.locator('#samBusyText').inner_text()
   assert page.locator('.sam-spinner').evaluate("e=>getComputedStyle(e).animationName==='sam-spin'")
   box=page.locator('#samBusy').bounding_box();view=page.locator('#canvasView').bounding_box()
   assert abs(box['x']+box['width']/2-view['x']-view['width']/2)<2;assert abs(box['y']+box['height']/2-view['y']-view['height']/2)<2
  assert page.locator('#track').is_disabled()
  click_point();queued();loader('推論');page.click('#clearMask');page.wait_for_function('() => document.querySelector("#jobState").textContent.includes("中止済み")');assert page.locator('#samBusy').is_hidden()
  with database(f.config) as (db,s):assert db.execute('SELECT count(*) FROM heads').fetchone()[0]==0;assert db.execute('SELECT count(*) FROM edit_presence WHERE dirty=1').fetchone()[0]==0
  click_point();queued();loader('推論');assert page.locator('#applyCandidate').is_disabled()
  with database(f.config) as (db,s):assert db.execute('SELECT count(*) FROM heads').fetchone()[0]==0
  # 連続クリックは最後の指定点へ集約し，古いジョブを確定しない．
  with page.expect_response(lambda r:r.request.method=='POST' and r.url.endswith('/jobs') and len(r.request.post_data_json['points'])==3) as submitted:
   click_point(33,24);click_point(36,24)
  assert submitted.value.status==200
  assert len(requests[-1]['points'])==3,requests
  assert run_once(f.config,MockAdapter());page.wait_for_function('() => !document.querySelector("#applyCandidate").disabled')
  with database(f.config) as (db,s):assert db.execute('SELECT count(*) FROM heads').fetchone()[0]==0
  # ラベルを変えた場合，古い候補・個体ID・追跡許可を持ち越さない．
  page.locator('#classPalette button').filter(has_text='第2ラベル').click();assert page.locator('#applyCandidate').is_disabled()
  click_point();queued();assert run_once(f.config,MockAdapter());page.wait_for_function('() => !document.querySelector("#applyCandidate").disabled');page.keyboard.press('f');page.wait_for_function('() => document.querySelector("#message").textContent.includes("ラベルを確定")')
  assert page.locator('#classValue').input_value()=='2';assert page.locator('#track').is_disabled()
  with database(f.config) as (db,s):
   head=db.execute('SELECT revision_id FROM heads WHERE frame_id=?',(f.mid+':0',)).fetchone()[0]
   mask,row=Operations(db,s,f.a).read(f.a._issue_after_authentication(f.uid),f.pid,f.mid+':0',head);assert set(mask.classes)=={0,2}
  count=counts();page.keyboard.press('t');assert counts()==count
  page.locator('#mediaList .media-open').filter(has_text='workflow.mp4').click();page.wait_for_function('() => document.querySelector("#frameInfo").textContent.includes("/ 9")');page.click('#positiveTool');click_point();queued()
  count=counts();page.click('#positiveTool');page.keyboard.press('t');assert counts()==count # 確定前は追跡不可
  assert run_once(f.config,MockAdapter());page.wait_for_function('() => !document.querySelector("#applyCandidate").disabled');page.keyboard.press('f');page.wait_for_function('() => !document.querySelector("#track").disabled')
  with database(f.config) as (db,s):start_revision=db.execute('SELECT revision_id FROM heads WHERE frame_id=?',(mid+':0',)).fetchone()[0]
  # 確定元0を保持したまま，別フレーム5と動画末尾9を確認してからTを押せる．
  page.click('#next');page.wait_for_function('() => document.querySelector("#frameInfo").textContent.includes("元f 5")');assert page.locator('#track').is_enabled();assert 'フレーム 0' in page.locator('#samFlowHint').inner_text()
  page.click('#next');page.wait_for_function('() => document.querySelector("#frameInfo").textContent.includes("元f 9")');assert page.locator('#track').is_enabled()
  page.fill('#trackStep','2') if page.locator('#trackStep').is_visible() else None
  page.locator('.tracking-options summary').click();page.fill('#trackStep','2');page.click('#positiveTool');page.keyboard.press('t');queued();assert requests[-1]['start']==0 and requests[-1]['end']==9 and requests[-1]['step']==2 and requests[-1]['seed_revision']==start_revision
  count=counts();page.keyboard.press('t');assert counts()==count;loader('追跡')
  # 再読込で失った画面状態は，自分の推論履歴から安全に再開できる．
  with database(f.config) as (db,s):track_id=db.execute('SELECT id FROM ai_jobs WHERE media_id=? ORDER BY created DESC LIMIT 1',(mid,)).fetchone()[0]
  page.reload();page.locator('#projects').wait_for(state='visible');page.get_by_role('button',name='開く',exact=True).first.click();page.locator('#mediaList .media-open').filter(has_text='workflow.mp4').click();page.wait_for_function('() => document.querySelector("#frameInfo").textContent.includes("/ 9")')
  page.wait_for_function('() => document.querySelector("#samFlowHint").textContent.includes("追跡中")');loader('追跡')
  assert run_once(f.config,MockAdapter());page.wait_for_function('() => document.querySelector("#message").textContent.includes("後続 4フレーム")');assert page.locator('#samBusy').is_hidden()
  with database(f.config) as (db,s):
   heads=dict((r['frame_id'],r['revision_id']) for r in db.execute('SELECT frame_id,revision_id FROM heads WHERE frame_id LIKE ?',(mid+':%',)))
   assert set(heads)=={mid+':'+str(n) for n in (0,2,4,6,8)},heads
   assert heads[mid+':0']==start_revision
  # 遅延した候補GETが別フレームへ表示されないことを実際のHTTPで検証．
  page.click('#positiveTool');click_point(20,20);queued();held=[]
  def hold(route):held.append((route,route.fetch()))
  page.route('**/candidates/0',hold)
  assert run_once(f.config,MockAdapter());page.wait_for_function('() => document.querySelector("#jobState").textContent.includes("推論完了")')
  for _ in range(40):
   if held:break
   page.wait_for_timeout(50)
  assert held
  page.click('#next');page.wait_for_function('() => document.querySelector("#frame").value==="5"')
  for route,response in held:route.fulfill(response=response)
  page.unroute('**/candidates/0');page.wait_for_timeout(150)
  assert page.locator('#candidateInfo').count()==0;assert page.locator('#applyCandidate').is_disabled();assert page.locator('#track').is_disabled()
  # 中止したジョブは保存されず，表示中の下書きも解除する．
  click_point();queued();page.click('#cancelJob');page.wait_for_function('() => document.querySelector("#message").textContent.includes("中止しました")')
  assert page.locator('#samBusy').is_hidden();assert page.locator('#applyCandidate').is_disabled()
  with database(f.config) as (db,s):assert db.execute('SELECT revision_id FROM heads WHERE frame_id=?',(mid+':0',)).fetchone()[0]==start_revision;assert db.execute('SELECT revision_id FROM heads WHERE frame_id=?',(mid+':5',)).fetchone() is None
  # 保存HTTP失敗を成功と表示せず，既存headを維持し，履歴から再試行できる．
  page.fill('#frame','0');page.locator('#frame').press('Enter');page.locator('#positiveTool').click();page.wait_for_function('() => document.querySelector("#frame").value==="0" && document.querySelector("#saveStatus").textContent==="保存済み"')
  with database(f.config) as (db,s):
   seed_job=db.execute('SELECT job_id FROM ai_candidates WHERE applied_revision=?',(start_revision,)).fetchone()[0]
   old_heads=[tuple(r) for r in db.execute('SELECT frame_id,revision_id FROM heads ORDER BY frame_id')]
  page.locator('#mediaList .media-open').filter(has_text='workflow.mp4').click();page.wait_for_function('() => !document.querySelector("#track").disabled')
  page.route('**/apply',lambda route:route.fulfill(status=500,content_type='application/json',body='{"detail":"simulated tracking save failure"}'))
  if not page.locator('#trackStep').is_visible():page.locator('.tracking-options summary').click()
  page.fill('#trackStep','2')
  page.click('#track');queued();assert run_once(f.config,MockAdapter());page.wait_for_function('() => document.querySelector("#message").textContent.includes("追跡結果を保存できません")')
  with database(f.config) as (db,s):
   assert [tuple(r) for r in db.execute('SELECT frame_id,revision_id FROM heads ORDER BY frame_id')]==old_heads
   failed_job=db.execute('SELECT id FROM ai_jobs WHERE media_id=? ORDER BY created DESC LIMIT 1',(mid,)).fetchone()[0]
  page.unroute('**/apply');page.locator('#mediaList .media-open').filter(has_text='workflow.mp4').click();page.wait_for_function('() => document.querySelector("#message").textContent.includes("後続 4フレーム")')
  assert page.locator('#extract,#previewCandidate,#applyAll,#hideCandidate,#aiModel,#objectId,#jobSelect,#deleteObject').count()==0
  assert not errors,errors
  output=artifact_dir('sam-click-workflow');page.screenshot(path=str(output/'workflow.png'))
  result=dict(auto_point_preview_confirm='passed',multiple_click_coalescing='passed',class_switch='passed',confirmed_only_T_tracking='passed',F_confirmation='passed',centered_inference_and_tracking_spinner=True,clear_draft_leaves_no_saved_mask=True,tracking_after_viewing_other_frames='passed',start_revision_preserved=True,stale_preview_rejected=True,tracking_resume_after_reload=True,failed_save_preserves_heads_and_retries=True,cancel_leaves_heads_unchanged=True,gpu_used=False,page_errors=errors)
  (output/'browser-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False));browser.close()
finally:
 server.should_exit=True;thread.join(10);f.tearDown()
