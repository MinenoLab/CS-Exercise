import sys,threading,time,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'tests')]
from test_web import WebTests
from backend.app.web import create_web_app
from playwright.sync_api import sync_playwright
import uvicorn
import socket
test_port=int(__import__('os').environ.get('UI_TEST_PORT','8082'))
with socket.socket() as probe:
 if probe.connect_ex(('127.0.0.1',test_port))==0:raise SystemExit('8082が使用中のため試験を開始しません．')
c=WebTests();c.setUp();server=uvicorn.Server(uvicorn.Config(create_web_app(c.config,c.web),host='127.0.0.1',port=test_port,log_level='error',proxy_headers=False));thread=threading.Thread(target=server.run);thread.start()
try:
 for _ in range(100):
  if server.started:break
  time.sleep(.05)
 with sync_playwright() as p:
  browser=p.chromium.launch(headless=True,executable_path=__import__('os').environ.get('CHROMIUM_EXECUTABLE'));page=browser.new_page(viewport={'width':1400,'height':950});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(f'http://127.0.0.1:{test_port}');page.fill('#username','admin');page.fill('#password','test-password-123');page.click('#loginForm button');page.locator('#projects').wait_for(state='visible');page.get_by_role('button',name='開く',exact=True).first.click();page.locator('#workspace').wait_for(state='visible')
  page.set_input_files('#uploadFile',{'name':'sample.png','mimeType':'image/png','buffer':c.picture()});page.locator('#mediaList .media-open').wait_for();page.locator('#mediaList .media-open').click();page.wait_for_function('() => document.querySelector("#frameInfo").textContent.includes("元フレーム")')
  page.click('#brushTool');canvas=page.locator('#canvas');box=canvas.bounding_box();page.mouse.click(box['x']+box['width']/2,box['y']+box['height']/2);page.wait_for_function('() => document.querySelector("#saveStatus").textContent==="保存済み"');page.click('#mediaList .media-open');page.wait_for_timeout(200)
  page.click('#editLabels');page.locator('#labelsDialog').wait_for(state='visible');page.click('#addClass');page.locator('.classRow').last.locator('input').nth(1).fill('第2クラス');page.click('#saveClasses');page.wait_for_function('() => document.querySelector("#classValue").options.length===2');page.locator('#labelsDialog .closeDialog').click()
  # Undo/Redo changes are persisted; failed saves must remain visibly unsaved.
  page.keyboard.press('Control+z');page.wait_for_function('() => document.querySelector("#saveStatus").textContent==="保存済み"')
  page.keyboard.press('Control+Shift+z');page.wait_for_function('() => document.querySelector("#saveStatus").textContent==="保存済み"')
  page.route('**/mask',lambda route: route.fulfill(status=500,content_type='application/json',body='{"detail":"simulated save failure"}') if route.request.method=='POST' else route.continue_())
  page.mouse.click(box['x']+box['width']/2,box['y']+box['height']/2)
  page.wait_for_function('() => document.querySelector("#saveStatus").textContent.includes("保存失敗")')
  page.unroute('**/mask');page.click('#next');page.wait_for_function('() => document.querySelector("#saveStatus").textContent==="保存済み"')
  print(json.dumps({'browser':'Chromium','login_upload_paint_autosave_reload_classes':'passed','page_errors':errors},ensure_ascii=False));assert not errors
  browser.close()
finally:
 server.should_exit=True;thread.join(10);c.tearDown()
