"""Public HTTP entry points and account boundaries."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import create_app
from kb.backend import Local
from kb.chat_protocol import CHECK
from kb.llm import ModelConfig
from kb.store import Store
from kb.users import Users


class FixtureModel:
    config = ModelConfig(model='fixture')

    def __init__(self):
        self.turns = []

    def complete(self, messages, schema=None, **options):
        system = messages[0]['content']
        payload = json.loads(messages[-1]['content'])
        if system == CHECK:
            return json.dumps({'verdicts': [{'id': c['id'], 'kind': 'requirement',
                                               'quotes': [{'id': ref['id'], 'text': ref['text'][:150]} for ref in c['sources']],
                                               'basis': 'Проверено по источнику и запросу.', 'decision': 'ok'}
                                              for c in payload['paragraphs']], 'uncovered': [], 'direct_quote': {'id': 0, 'text': ''}})
        self.turns.append(payload)
        source = payload['evidence'][0]
        return json.dumps({'action': 'answer', 'blocks': [{'text': source['text'], 'refs': [source['id']]}], 'tools': []})



class AppTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name) / 'app.sqlite', extended=True)
        self.users = Users(self.store.path)
        self.password = 'temporary-web-password'
        for username, role in (('alice', 'ib'), ('bob', 'ib'), ('operator', 'lead')):
            self.users.create(username, self.password, role)
        self.model = FixtureModel()
        self.app = create_app(self.store, Local(), self.model)
        self.client = TestClient(self.app, headers={'X-KB-Client': 'web'})
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def login(self, username):
        response = self.client.post('/api/login', json={'username': username, 'password': self.password})
        self.assertEqual(response.status_code, 200)
        self.assertIn('HttpOnly', response.headers['Set-Cookie'])

    def test_auth_csrf_and_role_gates(self):
        self.assertEqual(self.client.get('/api/chats').status_code, 401)
        self.assertEqual(self.client.post('/api/login', headers={'X-KB-Client': 'other'},
                                         json={'username': 'alice', 'password': self.password}).status_code, 403)
        self.login('alice')
        self.assertEqual(self.client.get('/api/reviews').status_code, 403)
        self.assertEqual(self.client.get('/api/users').status_code, 403)
        self.login('operator')
        self.assertEqual(self.client.get('/api/reviews').status_code, 200)
        self.assertEqual(self.client.patch('/api/users/alice', json={'profile': 'support'}).status_code, 204)
        self.assertEqual(self.users.directory()[0]['profile'], 'support')

    def test_chat_lifecycle_with_progress_and_revision_guard(self):
        self.login('alice')
        chat = self.client.post('/api/chats').json()
        path = '/api/chats/' + chat['id']
        response = self.client.post(path + '/turns', json={'question': 'Как подключиться к корпоративному VPN?', 'rev': chat['rev']})
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertTrue(all('stage' in item for item in events[:-1]))
        self.assertIn('vpn-connect@1#procedure', {s['ref'] for s in events[-1]['chat']['messages'][-1]['result']['sources']})
        self.assertNotIn('stats', events[-1]['chat']['messages'][-1])
        self.assertEqual(self.client.patch(path, json={'title': 'Старый запрос', 'rev': 0}).status_code, 409)
        renamed = self.client.patch(path, json={'title': 'Вход в сеть', 'rev': 1}).json()
        self.assertEqual(renamed['title'], 'Вход в сеть')
        diagnostics = self.client.get('/api/technical', params={'identifier': chat['id']}).json()['recent'][0]
        self.assertEqual(diagnostics['attempts'], 2)
        self.assertEqual(diagnostics['stages']['verification']['status'], 'ok')
        repeated = self.client.post(path + '/turns', json={'regenerate': True, 'rev': renamed['rev']})
        self.assertEqual(len(json.loads(repeated.text.splitlines()[-1])['chat']['messages']), 1)
        self.login('bob')
        self.assertEqual(self.client.delete(path).status_code, 404)
        self.assertEqual(self.client.get(path).status_code, 404)
        self.login('alice')
        self.assertEqual(self.client.delete(path).status_code, 204)
        self.assertEqual(self.client.get(path).status_code, 404)

    def test_batch_attachments_original_and_revoked_history(self):
        self.login('alice')
        raw = 'Маяк Саян хранится в шкафу Кедр.'.encode()
        files = [('files', ('Маяк.txt', raw)), ('files', ('Реестр.md', '# Окно\n\nЖурнал находится у смены.'.encode()))]
        uploaded = self.client.post('/api/documents/private', files=files)
        self.assertEqual(uploaded.status_code, 201)
        first, second = uploaded.json()
        self.assertEqual(self.client.get('/api/sources/download', params={'ref': first['ref']}).content, raw)
        chat = self.client.post('/api/chats').json()
        path = '/api/chats/' + chat['id']
        selection = [first['key'], second['key']]
        patched = self.client.patch(path, json={'rev': chat['rev'], 'selected': selection}).json()
        self.assertEqual(patched['selected'], selection)
        reply = self.client.post(path + '/turns', json={'question': 'Где хранится маяк Саян?', 'rev': patched['rev'],
                                                       'selected': selection})
        self.assertIn('шкафу Кедр', json.loads(reply.text.splitlines()[-1])['chat']['messages'][0]['result']['text'])
        self.assertEqual(self.client.delete('/api/documents/private/' + first['key'].split('@')[0]).status_code, 204)
        redacted = self.client.get(path).json()['messages'][0]
        self.assertTrue(redacted['unavailable'])
        self.assertNotIn('Кедр', redacted['result']['text'])
        self.login('bob')
        self.assertEqual(self.client.get('/api/sources', params={'ref': second['ref']}).status_code, 404)
        self.assertEqual(self.client.get('/api/sources/download', params={'ref': second['ref']}).status_code, 404)
        another = self.client.post('/api/chats').json()
        self.assertEqual(self.client.patch('/api/chats/' + another['id'],
                                          json={'rev': 0, 'selected': [second['key']]}).status_code, 404)

    def test_context_is_scoped_to_the_current_chat(self):
        self.login('alice')
        first, second = [self.client.post('/api/chats').json() for _ in range(2)]
        marker = 'Как подключить VPN на стенде Сапфир?'
        for chat, rev, question in ((first, 0, marker), (second, 0, 'Как подключить VPN?'),
                                    (first, 1, 'Какой профиль VPN выбрать?')):
            response = self.client.post(f'/api/chats/{chat["id"]}/turns', json={'question': question, 'rev': rev})
            self.assertEqual(response.status_code, 200)
            self.assertIn('chat', json.loads(response.text.splitlines()[-1]))
        self.assertEqual(self.model.turns[1]['dialogue'], [])
        self.assertEqual(self.model.turns[2]['dialogue'], [marker])

    def test_batch_is_atomic_if_a_document_is_invalid(self):
        self.login('alice')
        files = [('files', ('good.txt', b'Private text.')), ('files', ('invalid.txt', b'\xff'))]
        self.assertEqual(self.client.post('/api/documents/private', files=files).status_code, 400)
        self.assertFalse(self.store.private('alice'))

    def test_legacy_history_migration_respects_role_and_owner(self):
        self.login('alice')
        workspace = self.app.state.workspace
        revision = workspace.revision('ib', 'alice')
        scope = json.dumps(['ib', 'ИИ-ответ', None, revision, 'local', 'example'], ensure_ascii=False)
        self.store.save_conversation('alice', scope, 'legacy', {'messages': [
            {'question': 'Старый вопрос', 'result': {'kind': 'answer', 'text': 'Старый ответ', 'sources': []}}],
            'selected': []})
        self.assertEqual(self.client.get('/api/chats').json()[0]['title'], 'Старый вопрос')
        self.login('bob')
        self.assertEqual(self.client.get('/api/chats/legacy').status_code, 404)
