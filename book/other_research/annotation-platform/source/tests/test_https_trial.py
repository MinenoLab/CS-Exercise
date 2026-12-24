"""公開設定例を使い，一時プロジェクトに対する試用者の操作を検証する．"""
from http.cookies import SimpleCookie
from pathlib import Path
import subprocess
import tomllib
import unittest

from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from backend.app.exports import export_once
from backend.app.web import create_web_app
import test_web


class HttpsTrialTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_web.WebTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        example = Path(__file__).resolve().parents[1] / 'config/web.https.example.toml'
        options = tomllib.loads(example.read_text())
        host, = options['allowed_hosts']
        self.origin = 'https://' + host
        self.app = create_web_app(self.fixture.config, example)

    def client(self, peer='127.0.0.1'):
        # The browser sees HTTPS. The tunnel's final hop to Uvicorn uses HTTP.
        trusted_proxy = ProxyHeadersMiddleware(self.app, trusted_hosts='127.0.0.1')

        async def origin_app(scope, receive, send):
            if scope['type'] == 'http':
                scope = dict(scope, scheme='http')
            await trusted_proxy(scope, receive, send)

        client = TestClient(origin_app, base_url=self.origin, client=(peer, 50000),
                            headers={'origin': self.origin, 'x-forwarded-proto': 'https'})
        self.addCleanup(client.close)
        return client

    def assert_secure_cookie(self, response, name):
        cookies = SimpleCookie()
        for header in response.headers.get_list('set-cookie'):
            cookies.load(header)
        cookie = cookies[name]
        self.assertTrue(cookie['secure'])
        self.assertTrue(cookie['httponly'])
        self.assertEqual(cookie['samesite'].lower(), 'strict')

    def login(self, client, name):
        response = client.get('/api/session')
        self.assert_secure_cookie(response, 'precsrf')
        response = client.post('/api/login', json={'username': name, 'password': 'test-password-123'},
                               headers={'x-csrf-token': response.json()['csrf']})
        self.assertEqual(response.status_code, 200, response.text)
        self.assert_secure_cookie(response, 'session')
        client.headers['x-csrf-token'] = response.json()['csrf']

    def test_editor_save_and_reload_through_proxy(self):
        f = self.fixture
        client = self.client()
        self.login(client, 'editor')
        projects = client.get('/api/projects').json()
        self.assertEqual([item['id'] for item in projects], [f.pid])
        response = client.post(f'/api/projects/{f.pid}/media',
                               files={'file': ('trial.png', f.picture(), 'image/png')})
        self.assertEqual(response.status_code, 200, response.text)
        frame = f"/api/projects/{f.pid}/media/{response.json()['id']}/frames/0"
        self.assertEqual(client.get(frame + '/image').content[:8], b'\x89PNG\r\n\x1a\n')
        classes = [0, 1] * 6
        response = client.post(frame + '/mask', json={
            'width': 4, 'height': 3, 'classes': classes, 'owners': [0] * 12,
            'objects': {}, 'class_set': f.sid, 'expected_revision': None,
        })
        self.assertEqual(response.status_code, 200, response.text)
        revision = response.json()['revision']
        self.assertEqual(client.post('/api/logout').status_code, 200)
        self.assertEqual(client.get(frame + '/mask').status_code, 401)
        reopened = self.client()
        self.login(reopened, 'editor')
        saved = reopened.get(frame + '/mask').json()
        self.assertEqual((saved['classes'], saved['revision']), (classes, revision))

    def test_origin_requires_trusted_proxy(self):
        self.assertEqual(self.client().get('/api/session', headers={'host': 'other.invalid'}).status_code, 400)
        client = self.client(peer='192.0.2.20')
        response = client.get('/api/session')
        response = client.post('/api/login', json={'username': 'editor', 'password': 'test-password-123'},
                               headers={'x-csrf-token': response.json()['csrf']})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()['detail'], '送信元が一致しません．')

    def test_trial_data_requires_membership_and_export_permission(self):
        f = self.fixture
        admin = self.client()
        self.login(admin, 'admin')
        # Place actual video, mask and completed ZIP in the other project.
        project = f'/api/projects/{f.other}'
        classes = admin.post(project + '/classes', json={'classes': [
            {'value': 1, 'name': '対象', 'color': '#008800'},
        ]})
        class_set = classes.json()['id']
        video = f.base / 'trial.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=16x16:r=1:d=1',
                        '-threads', '1', '-pix_fmt', 'yuv420p', str(video)], check=True)
        with video.open('rb') as stream:
            uploaded = admin.post(project + '/media', files={'file': ('trial.mp4', stream, 'video/mp4')})
        media = project + '/media/' + uploaded.json()['id']
        frame = media + '/frames/0'
        admin.post(media + '/review-targets', json={'class_set': class_set, 'stride': 1}).raise_for_status()
        revision = admin.post(frame + '/mask', json={
            'width': 16, 'height': 16, 'classes': [1] * 256, 'owners': [0] * 256,
            'class_set': class_set,
        }).json()['revision']
        admin.post(frame + '/review', json={'expected_revision': revision}).raise_for_status()
        version = admin.post(media + '/approve').json()['id']
        job = admin.post(project + '/exports', json={'versions': [version], 'format': 'png'}).json()['id']
        self.assertTrue(export_once(f.config))
        download = project + '/exports/' + job + '/download'

        guest = self.client()
        editor = self.client()
        self.login(editor, 'editor')
        for path in [media + '/preview-video', frame + '/image', frame + '/mask', download]:
            with self.subTest(path=path):
                self.assertEqual(admin.get(path).status_code, 200)
                self.assertEqual(guest.get(path).status_code, 401)
                self.assertEqual(editor.get(path).status_code, 403)
        admin.post(project + '/members', json={'user_id': f.eid, 'role': 'viewer'}).raise_for_status()
        self.assertEqual(editor.get(frame + '/mask').json()['revision'], revision)
        self.assertEqual(editor.get(download).status_code, 403)
