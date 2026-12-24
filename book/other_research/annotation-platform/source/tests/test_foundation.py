from pathlib import Path
import json,logging,tempfile,unittest
from unittest.mock import patch
from backend.app.settings import Settings, ConfigurationError
from backend.app.main import create_app
ROOT=Path(__file__).resolve().parents[1]
class FoundationTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(prefix='annotation-platform-test-',dir='/tmp');self.base=Path(self.tmp.name)
  self.protected = self.base/'separate-app'/'protected'
  self.protected.mkdir(parents=True)
  local = self.base/'local.toml'
  local.write_text('protected_dirs = [' + json.dumps(str(self.protected)) + ']')
  policy = patch('backend.app.settings.LOCAL_CONFIG', local)
  policy.start()
  self.addCleanup(policy.stop)
  self.data=self.base/'data';self.data.mkdir();self.config=self.base/'config.toml'
  self.values=dict(app_id='annotation-platform',code_dir=str(ROOT),data_dir=str(self.data),database_path=str(self.data/'db/platform.sqlite3'),log_path=str(self.data/'logs/test.log'),web_port=8082,inference_url='',gpu_enabled=False,backup_dir='')
 def tearDown(self):
  for name,logger in list(logging.Logger.manager.loggerDict.items()):
   if name.startswith('annotation-platform.') and isinstance(logger,logging.Logger):
    for h in logger.handlers[:]:h.close();logger.removeHandler(h)
  self.tmp.cleanup()
 def load(self,**updates):
  self.config.write_text('\n'.join(f'{k} = {json.dumps(v)}' for k,v in (self.values|updates).items()))
  return Settings.load(self.config)
 def test_valid(self):
  s=self.load();self.assertEqual(s.data_dir,self.data);self.assertFalse(s.gpu_enabled);self.assertIsNone(s.inference_url)
 def test_local_path_protection_requires_valid_config(self):
  for contents in (None, 'other = []', 'protected_dirs = ["relative"]', 'protected_dirs = [7]'):
   with self.subTest(contents=contents):
    policy = self.base/'invalid-policy.toml'
    if contents is not None:
     policy.write_text(contents)
    with patch('backend.app.settings.LOCAL_CONFIG', policy), self.assertRaises(ConfigurationError):
     self.load()
    self.assertEqual(list(self.data.iterdir()), [])
 def test_rejections(self):
  cases=[dict(data_dir=str(self.protected)),dict(data_dir=str(self.protected/'data')),dict(data_dir=str(self.protected.parent)),dict(data_dir=str(ROOT)),dict(data_dir='data'),dict(database_path=str(self.base/'db')),dict(log_path=str(self.protected/'data/forbidden')),dict(gpu_enabled=True),dict(inference_url='http://127.0.0.1:8000'),dict(backup_dir=str(self.protected.parent)),dict(backup_dir=str(self.data/'backup')),dict(code_dir=str(self.data)),dict(app_id='leaf-studio')]
  cases += [dict(web_port=p) for p in (8080,8000,True,0,65536)]
  for case in cases:
   with self.subTest(case=case),self.assertRaises(ConfigurationError):self.load(**case)
  self.assertEqual(list(self.data.iterdir()),[])
 def test_missing(self):
  del self.values['data_dir']
  with self.assertRaises(ConfigurationError):self.load()
  with self.assertRaises(ConfigurationError):create_app(self.config)
  self.assertEqual(list(self.data.iterdir()),[])
 def test_missing_file(self):
  with self.assertRaises(ConfigurationError):Settings.load(self.config)
 def test_malformed(self):
  self.config.write_text('x = [')
  with self.assertRaises(ConfigurationError):Settings.load(self.config)
 def test_symlink_data(self):
  link=self.base/'link';link.symlink_to(self.protected,target_is_directory=True)
  with self.assertRaises(ConfigurationError):self.load(data_dir=str(link))
 def test_symlink_log(self):
  (self.data/'logs').symlink_to(self.protected/'data',target_is_directory=True)
  with self.assertRaises(ConfigurationError):self.load()
 def test_symlink_database(self):
  p=self.data/'database';p.symlink_to(self.protected/'data/studio.sqlite3')
  with self.assertRaises(ConfigurationError):self.load(database_path=str(p))
 def test_backup_disabled(self):
  with self.assertRaises(ConfigurationError):self.load().require_backup()
 def test_dedicated_inference_config(self):
  self.assertEqual(self.load(inference_url='http://127.0.0.1:8002').inference_url,'http://127.0.0.1:8002')
 def test_initialization_no_connection_or_protected_write(self):
  self.load()
  import builtins
  actual=builtins.open
  def guard(file,mode='r',*a,**kw):
   if isinstance(file,(str,Path)) and any(c in mode for c in 'wax+'):
    p=Path(file).resolve()
    if p==self.protected or p.is_relative_to(self.protected):raise AssertionError('既存領域への書き込み')
   return actual(file,mode,*a,**kw)
  with patch('sqlite3.connect',side_effect=AssertionError('DB接続')),patch('socket.socket.connect',side_effect=AssertionError('ネットワーク接続')),patch('socket.create_connection',side_effect=AssertionError('ネットワーク接続')),patch('builtins.open',side_effect=guard):
   app=create_app(self.config)
   result=next(r for r in app.routes if r.path=='/health').endpoint()
   self.assertEqual(result,dict(app_id='annotation-platform',status='ok',stage='4-1',gpu_enabled=False))
  self.assertFalse((self.data/'db/platform.sqlite3').exists())
  self.assertTrue((self.data/'logs/test.log').is_file())
