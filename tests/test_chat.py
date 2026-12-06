"""Model-directed routing, evidence audits and read-only safety."""
import json
from pathlib import Path
import tempfile
import unittest

from kb.backend import Local
from kb.chat import ChatAssistant, CHECK, INTENT_CHECK, PLAN, checked_blocks
from kb.llm import ModelConfig, ModelError
from kb.store import Store
from kb.workspace import Workspace


def plan(action='search', queries=(), goal='fact', message=''):
    return {'action': action, 'goal': goal, 'queries': list(queries), 'scope': 'library', 'message': message}


def answer(text, *ids):
    return {'status': 'answer', 'blocks': [{'text': text, 'ids': list(ids)}]}


class ScriptedModel:
    config = ModelConfig(model='fixture')

    def __init__(self, replies, provider='local'):
        self.replies = iter(replies)
        self.calls = []
        self.config = ModelConfig(provider=provider)

    def complete(self, messages, schema=None):
        data = json.loads(messages[-1]['content'])
        self.calls.append((messages[0]['content'], data))
        if messages[0]['content'] == INTENT_CHECK:
            return '{"accept":true}'
        reply = next(self.replies)
        return json.dumps(reply(data) if callable(reply) else reply, ensure_ascii=False)


class DialogueTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Path(directory.name) / 'chat.sqlite', extended=True)
        self.workspace = Workspace(self.store, Local(), search_only=True)

    def ask(self, model, question, history=(), selected=()):
        events = list(ChatAssistant(self.workspace, model).stream('ib', 'alice', question, history, selected))
        self.assertTrue(all(set(event) == {'stage'} for event in events[:-1]))
        return events[-1]

    def test_model_controls_lookup_and_rewrite_using_history(self):
        def use(source_id):
            return lambda payload: next(answer(
                s['text'] if source_id != 'vpn-connect@1#procedure' else
                'Откройте «Банк-Лаб VPN», выберите «Учебный контур» и подтвердите второй фактор.',
                s['id']) for s in payload['evidence']
                if ('Подключение' if source_id == 'vpn-connect@1#procedure' else 'сертификата') in s['title'])

        model = ScriptedModel([
            plan(queries=['подключение учебного VPN'], goal='procedure'), use('vpn-connect@1#procedure'), {'accept': True},
            plan(queries=['ошибка сертификата VPN'], goal='diagnose'), use('vpn-error@1#procedure'), {'accept': True},
            plan(action='rewrite'), use('vpn-error@1#procedure'), {'accept': True},
        ])
        history = []
        for question, ref, action in (
                ('С чего начать вход в закрытую сеть?', 'vpn-connect@1#procedure', 'search'),
                ('Клиент ругается на сертификат. Что мне теперь делать?', 'vpn-error@1#procedure', 'search'),
                ('Объясни это короче', 'vpn-error@1#procedure', 'rewrite')):
            final = self.ask(model, question, history)
            self.assertEqual(final['stats']['action'], action)
            self.assertEqual(final['result']['delivery'], 'model')
            self.assertEqual([s['ref'] for s in final['result']['sources']], [ref])
            history.append({'question': question, 'result': final['result']})
        plans = [payload for prompt, payload in model.calls if prompt == PLAN]
        self.assertIn('закрытую сеть', plans[1]['recent'][0]['user'])

    def test_question_and_model_output_are_never_sources(self):
        for text, ids in [('Разрешение действует 78 дней.', [1]), ('Открой файл.', [19]), ('[ссылка](https://test.invalid)', [1])]:
            with self.subTest(text=text), self.assertRaises(ModelError):
                checked_blocks(answer(text, *ids), {1: {'text': 'Заявку согласует дежурный, срок один день.'}})

    def test_training_context_cannot_be_substituted_by_a_live_procedure(self):
        evidence = {1: {'text': 'Откройте учебный клиент «Банк-Лаб VPN». Выберите профиль «Учебный контур».'}}
        with self.assertRaises(ModelError):
            checked_blocks(answer('Откройте корпоративный VPN и выберите корпоративный профиль.', 1), evidence)
        status, _ = checked_blocks(answer('В учебном клиенте выберите «Учебный контур».', 1), evidence)
        self.assertEqual(status, 'answer')

    def test_semantically_unverified_text_is_replaced_by_exact_evidence(self):
        def draft(payload):
            return answer('Для учебного VPN не выбирайте профиль «Учебный контур».', payload['evidence'][0]['id'])

        model = ScriptedModel([plan(queries=['подключение к VPN']), draft, {'accept': False}, draft, {'accept': False}])
        final = self.ask(model, 'Как подключиться к VPN?')
        self.assertEqual(final['result']['delivery'], 'extract')
        self.assertNotIn('не выбирайте', final['result']['text'])
        self.assertTrue(final['result']['blocks'][0]['verbatim'])
        self.assertEqual(final['stats']['attempts'], 5)

    def test_no_search_for_verified_social_reply(self):
        model = ScriptedModel([plan('talk', message='Здравствуйте! Чем помочь?'), {'accept': True}])
        final = self.ask(model, 'Привет!')
        self.assertEqual(final['result']['kind'], 'conversation')
        self.assertEqual(final['result']['sources'], [])
        self.assertEqual(model.calls[1][0], CHECK)

    def test_follow_up_probe_cannot_introduce_a_second_system(self):
        row = self.workspace.read('ib', 'alice', 'vpn-connect@1#procedure')
        previous = [{'question': 'Как подключиться к VPN?', 'result': {
            'kind': 'answer', 'text': row['text'], 'sources': [row]}}]

        def compose(payload):
            self.assertTrue(all('VPN' in section['title'] for section in payload['evidence']))
            source = next(section for section in payload['evidence'] if 'сертификата' in section['title'])
            return answer(source['text'], source['id'])

        model = ScriptedModel([plan(queries=['ошибка учебного VPN', 'вход в SIEM'], goal='diagnose'),
                               compose, {'accept': True}])
        final = self.ask(model, 'А если не получается?', previous)
        self.assertEqual([s['ref'] for s in final['result']['sources']], ['vpn-error@1#procedure'])

    def test_external_provider_receives_no_private_attachment(self):
        meta = {'id': 'private', 'rule': 'private', 'title': 'Личный документ', 'version': 1,
                'roles': ['ib'], 'area': 'личные', 'priority': 40, 'contact': 'Автор',
                'sections': [{'key': 'one', 'text': 'Маяк Саян.'}]}
        key = self.store.upload_private('alice', 'ib', meta, 'sayan.txt', b'Private') + '@1'
        model = ScriptedModel([], 'gigachat')
        final = self.ask(model, 'Прочитай файл', selected=[key])
        self.assertEqual(final['result']['kind'], 'refused')
        self.assertEqual(model.calls, [])
