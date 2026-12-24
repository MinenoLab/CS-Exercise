import unittest,tempfile,json,io
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import httpx
from backend.app.adapters import Sam3LocalAdapter
from backend.app.sam_service import gpu_status
class LocalSamTests(unittest.TestCase):
 def test_binary_mask_holes_and_cleanup(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'token').write_text('secret');frame=p/'frame.png';Image.new('RGB',(3,3)).save(frame);mask=Image.new('L',(3,3),255);mask.putpixel((1,1),0);buffer=io.BytesIO();mask.save(buffer,format='PNG');calls=[]
   def handle(r):
    calls.append((r.method,r.url.path));self.assertEqual(r.headers['authorization'],'Bearer secret')
    if r.method=='POST':return httpx.Response(200,json={'id':'job'})
    if r.url.path=='/jobs/job/frames/0':return httpx.Response(200,content=buffer.getvalue())
    if r.method=='DELETE':return httpx.Response(200,json={'ok':True})
    return httpx.Response(200,json={'state':'completed','frames':[0]})
   original=httpx.Client
   def client(*a,**kw):return original(*a,**kw,transport=httpx.MockTransport(handle))
   with patch('httpx.Client',client):out=list(Sam3LocalAdapter('http://127.0.0.1:8002',True,p/'token').predict([frame],{'width':3,'height':3,'points':[[0,0,1]]},{'class_value':2,'object_id':7},lambda:None))
   self.assertEqual(out[0].classes[4],0);self.assertEqual(sum(v!=0 for v in out[0].classes),8);self.assertEqual(set(out[0].owners),{0,7});self.assertIn(('DELETE','/jobs/job'),calls)
 def test_other_gpu_process_blocks(self):
  result=type('Result',(),{'stdout':'1234, python train.py\n71500, /usr/libexec/gnome-remote-desktop-daemon\n'})()
  with patch('subprocess.run',return_value=result),patch('subprocess.check_output',return_value='30000\n'):
   self.assertTrue(gpu_status()['research_busy']);self.assertFalse(gpu_status([1234])['research_busy'])
