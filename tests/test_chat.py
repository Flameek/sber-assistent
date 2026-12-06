"""Contract tests for structured routing, source proofs and publication."""
import json
from pathlib import Path
import tempfile
import unittest

from kb.backend import Local
from kb.chat import ChatAssistant, ASSEMBLE, CHECK, PLAN, SCENARIO, backed_text, parse_audit, parse_draft
from kb.llm import ModelConfig
from kb.store import Store
from kb.workspace import Workspace


def task(question, *, queries=(), scope='auto', goal='fact', followup=False):
    return {'question': question, 'queries': list(queries), 'scope': scope, 'goal': goal, 'followup': followup}


def plan(*tasks, action='search', message='', correction=False):
    return {'action': action, 'tasks': list(tasks), 'message': message, 'correction': correction, 'catalog_query': ''}


def draft(*items):
    return {'parts': [{'id': part, 'claims': [{'text': text, 'ids': [ref]}], 'gap': ''}
                      for part, text, ref in items]}


def proposal(text, ref):
    return {'claims': [{'text': text, 'ids': [ref]}], 'gap': ''}


def audit(payload):
    return {'claims': [{'id': claim['id'], 'proof': True, 'applies': True, 'note': ''} for claim in payload['claims']],
            'missing': False}


class ScriptedModel:
    def __init__(self, replies, provider='local'):
        self.replies = iter(replies)
        self.calls = []
        self.config = ModelConfig(provider=provider)

    def complete(self, messages, schema=None, **options):
        data = json.loads(messages[-1]['content'])
        self.calls.append((messages[0]['content'], data))
        if 'previous_plan' in data:
            return json.dumps(data['previous_plan'], ensure_ascii=False)
        if messages[0]['content'] == ASSEMBLE:
            return json.dumps({'gaps': [p['id'] for p in data['unanswered']]})
        if messages[0]['content'] == SCENARIO:
            return json.dumps({'question': data['question'], 'conditions': [t['user'] for t in data['history']], 'excluded': []},
                              ensure_ascii=False)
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
        return events[-1]['result']

    @staticmethod
    def select(payload, title, part=1):
        return next(s for s in payload['evidence'] if title in s['title'])

    def test_partial_answer_keeps_item_checking_independent(self):
        def compose(title):
            def response(payload):
                source = self.select(payload, title)
                return proposal(source['text'], source['id'])
            return response

        def reject_second(payload):
            checked = audit(payload)
            checked['claims'][0].update(applies=False, note='Ответил о другой операции')
            return checked

        model = ScriptedModel([
            plan(task('Как подключиться к VPN?'), task('Как удалить SIEM?')),
            compose('Подключение'), audit, compose('SIEM'), reject_second,
            {'claims': [], 'gap': 'Удаление SIEM'},
        ])
        actual = self.ask(model, 'Хочу подключиться к VPN и удалить SIEM')
        self.assertEqual(actual['kind'], 'partial')
        self.assertEqual([s['ref'] for s in actual['sources']], ['vpn-connect@1#procedure'])
        self.assertIn('Не нашёл подтверждённых', actual['text'])

    def test_unauthorized_ids_and_wrong_parameters_cannot_be_audited(self):
        evidence = {1: (None, 'Срок обращения 17 дней.'), 2: (None, 'Выберите учебный профиль.')}
        claims, _, issues = parse_draft(draft((1, 'Срок 78 дней.', 1), (2, 'Срок обращения 17 дней.', 1)),
                                        evidence, {1: {1}, 2: {2}})
        self.assertFalse(claims)
        self.assertEqual(len(issues), 2)
        self.assertFalse(parse_draft(draft((1, 'Выберите корпоративный профиль.', 2)), evidence, {1:{2}})[0])

    def test_paraphrase_cannot_turn_actor_into_recipient(self):
        support = [(None, 'Для выдачи техник показывает карточку 604.')]
        self.assertTrue(backed_text('Техник показывает карточку 604.', support))
        self.assertFalse(backed_text('При передаче технику показывают карточку 604.', support))

    def test_contextual_exclusion_is_not_overridden_by_a_verbatim_source(self):
        text = 'Сообщение передают Ирине Волковой.'
        evidence = {1:(None, text), 2:(None, 'Дальнейший адресат в инструкции отсутствует.')}
        claims, _, issues = parse_draft(draft((1, text, 1)), evidence, {1:{1, 2}}, ['Ирина Волкова'])
        self.assertEqual(claims, [])
        self.assertEqual(len(issues), 1)
        available = parse_draft(draft((1, evidence[2][1], 2)), evidence, {1:{1, 2}}, ['Ирина Волкова'])[0]
        self.assertEqual(available[0]['ids'], [2])

    def test_missing_duplicate_or_negative_verdict_fails_closed(self):
        claims = [{'id': i, 'part': 1, 'text': 'Утверждение', 'ids': [1]} for i in range(1, 5)]
        output = {'claims': [{'id': 1, 'proof': True, 'applies': True},
                             {'id': 2, 'proof': True, 'applies': False},
                             {'id': 3, 'proof': True, 'applies': True}, {'id': 3, 'applies': False}],
                  'missing': True}
        passed, missing, _ = parse_audit(output, claims, {1:(None, 'Утверждение')})
        self.assertEqual(passed, {1})
        self.assertTrue(missing)

        output = {'claims': [{'id': 1, 'proof': False, 'applies': True}], 'missing': False}
        passed, _, _ = parse_audit(output, claims, {1:(None, 'Утверждение')})
        self.assertEqual(passed, {1})

    def test_history_and_past_answer_have_separate_roles_and_feedback_is_used(self):
        row = self.workspace.read('ib', 'alice', 'vpn-connect@1#procedure')
        prior = [{'question': 'Ранее клиент не запускался.', 'result': {'kind': 'answer',
                  'text': 'Ошибочный совет.', 'sources': [row]}},
                 {'question': 'И профиль тоже недоступен.', 'result': {'kind': 'missing', 'text': 'Не знаю.', 'sources': []}}]

        def compose(payload):
            e = self.select(payload, 'Подключение')
            self.assertEqual(payload['history'], [])
            self.assertNotIn('last_reply', payload)
            self.assertIn('И профиль тоже недоступен.', payload['situation']['conditions'])
            return proposal(e['text'], e['id'])

        def reject(payload):
            return {'claims': [{'id': payload['claims'][0]['id'], 'proof': False, 'applies': False, 'note': 'Профиль недоступен'}],
                    'missing': True}

        def repair(payload):
            self.assertEqual(payload['feedback'][0]['note'], 'Профиль недоступен')
            return {'claims': [], 'gap': 'Действия при недоступном профиле'}

        model = ScriptedModel([plan(task('Что делать при недоступном профиле VPN?', followup=True), correction=True),
                               compose, reject, repair, {'ids': []}])
        actual = self.ask(model, 'Исправь совет. А дальше что?', prior)
        self.assertEqual(actual['kind'], 'missing')
        self.assertFalse(actual['sources'])
        self.assertNotIn('Ошибочный совет', actual['text'])

    def test_previous_scenario_is_available_only_in_the_same_document_scope(self):
        previous = {'question': 'Вход через запасной канал уже исключили.', 'selected': [],
                    'situation': {'question': 'Проверить рабочий канал', 'conditions': ['Запасной канал недоступен.']},
                    'result': {'kind': 'missing', 'text': 'Уточните процедуру.', 'sources': []}}
        model = ScriptedModel([plan(action='talk', message='Здравствуйте! Чем помочь?'), {'accept': True}])
        self.ask(model, 'Привет!', [previous])
        self.assertEqual(model.calls[0][1]['previous_situation'], previous['situation'])
        key = self.private('alice', 'рабочий документ')
        model = ScriptedModel([plan(action='talk', message='Здравствуйте! Чем помочь?'), {'accept': True}])
        self.ask(model, 'Привет!', [previous], selected=[key])
        self.assertIsNone(model.calls[0][1]['previous_situation'])

    def test_no_search_for_verified_social_reply(self):
        model = ScriptedModel([plan(action='talk', message='Здравствуйте! Чем помочь?'), {'accept': True}])
        self.assertEqual(self.ask(model, 'Привет!')['kind'], 'conversation')

    def test_catalogue_is_generated_only_from_visible_rows(self):
        self.private('bob', 'секретный раздел Барс')
        self.private('alice', 'личное дежурство')
        model = ScriptedModel([{**plan(action='catalog'), 'catalog_query': 'vpn'}])
        actual = self.ask(model, 'Какие есть документы?')
        self.assertEqual(actual['kind'], 'catalog')
        self.assertNotIn('Барс', actual['text'])
        self.assertNotIn('Барс', json.dumps(model.calls, ensure_ascii=False))
        self.assertTrue(actual['sources'])
        for source in actual['sources']:
            raw = self.workspace.read('ib', 'alice', source['ref'])['text']
            self.assertIn(' '.join(source['quote'].split()), ' '.join(raw.split()))
        self.assertEqual(model.calls[0][0], PLAN)

    def private(self, owner, title):
        meta = {'id': 'private', 'rule': 'private', 'title': title, 'version': 1,
                'roles': ['ib'], 'area': 'личные', 'priority': 40, 'contact': 'Автор',
                'sections': [{'key': 'one', 'text': 'Маяк Саян.'}]}
        return self.store.upload_private(owner, 'ib', meta, 'sayan.txt', b'Private') + '@1'

    def test_external_provider_receives_no_private_attachment(self):
        key = self.private('alice', 'личный документ')
        model = ScriptedModel([], 'gigachat')
        self.assertEqual(self.ask(model, 'Прочитай файл', selected=[key])['kind'], 'refused')
        self.assertEqual(model.calls, [])
