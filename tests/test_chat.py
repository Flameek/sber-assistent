"""Contracts for model decisions, source validation and publication."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kb.backend import Local
from kb.chat import ChatAssistant, backed_text, candidate_blocks, dialogue_context, review_blocks
from kb.chat_evidence import Knowledge
from kb.chat_protocol import CHECK, WRITE
from kb.importer import import_document
from kb.llm import ModelConfig
from kb.store import Store
from kb.workspace import Workspace


def lookup(query, *, kind='search', scope='auto', mode='find'):
    return {'kind': kind, 'query': query, 'scope': scope, 'mode': mode}


def draft(*blocks, action='answer', tools=()):
    return {'action': action, 'blocks': list(blocks), 'tools': list(tools)}


def block(text, *refs, kind='requirement'):
    return {'text': text, 'refs': list(refs), 'kind': kind}


def audit(payload, uncovered=()):
    return {'verdicts': [{'id': b['id'], 'kind': b['kind'],
                          'quotes': [{'id': ref['id'], 'text': ref['text'][:150]} for ref in b['sources']],
                          'basis': 'Проверено по источнику и запросу.', 'decision': 'ok'} for b in payload['paragraphs']],
            'uncovered': list(uncovered), 'direct_quote': {'id': 0, 'text': ''}}


class ScriptedModel:
    def __init__(self, replies, provider='local'):
        self.replies = iter(replies)
        self.calls = []
        self.config = ModelConfig(provider=provider)
        self.draft = []

    def complete(self, messages, schema=None, **options):
        payload = json.loads(messages[-1]['content'])
        system = messages[0]['content']
        self.calls.append((system, payload))
        reply = next(self.replies)
        if system == CHECK:
            payload = {**payload, 'paragraphs': [{**p, 'kind': self.draft[p['id'] - 1]['kind']}
                                                  for p in payload['paragraphs']]}
        value = reply(payload) if callable(reply) else reply
        if system == WRITE:
            self.draft = value['blocks']
            value = {**value, 'blocks': [{k: b[k] for k in ('text', 'refs')} for b in self.draft]}
        return json.dumps(value, ensure_ascii=False)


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

    def private(self, owner, title, raw):
        raw = raw.encode()
        doc = import_document(title + '.md', raw, {'id': 'practice', 'rule': 'practice', 'title': title,
            'version': 1, 'priority': 40, 'roles': ['ib'], 'area': 'practice', 'contact': 'Автор'})
        return self.store.upload_private(owner, 'ib', doc, title + '.md', raw) + '@1'

    def test_synthesis_and_review_see_same_dialogue_without_treating_it_as_proof(self):
        key = self.private('alice', 'Опись', 'Пломбу проверяет координатор. Хранение длится 12 часов.')
        history = [{'question': 'Пломбу уже проверили', 'selected': [key],
                    'result': {'kind': 'answer', 'text': 'У вас было 20 часов.', 'sources': []}}]

        def write(payload):
            self.assertEqual(payload['dialogue'][0], 'Пломбу уже проверили')
            self.assertNotIn('У вас было 20 часов.', str(payload['evidence']))
            source = next(s for s in payload['evidence'] if s['title'] == 'Опись')
            return draft(block('Хранение длится 12 часов.', source['id']),
                         block('Если прошло 13 часов, срок превышен на час.', source['id'], kind='inference'))

        model = ScriptedModel([write, audit])
        turn = self.ask(model, 'Храним уже 13 часов. Срок прошёл?', history, [key])
        self.assertEqual([system for system, _ in model.calls], [WRITE, CHECK])
        self.assertIn('**Вывод.**', turn['result']['text'])
        self.assertEqual(turn['stats']['stages']['context']['turns'], 1)
        self.assertEqual(turn['stats']['stages']['verification']['accepted'], 2)

    def test_partial_answer_preserves_accepted_blocks_and_omits_failed_claim(self):
        key = self.private('alice', 'Опись', 'Носитель хранится в ячейке Ольха.')

        def write(payload):
            ref = payload['evidence'][0]['id']
            return draft(block('Носитель хранится в ячейке Ольха.', ref), block('Ночью звоните координатору.', ref))

        def review(payload):
            data = audit(payload, uncovered=['Контакт для звонка ночью'])
            data['verdicts'][1].update(decision='unsupported')
            return data

        model = ScriptedModel([write, review])
        turn = self.ask(model, 'Где хранится носитель и кому звонить ночью?', selected=[key])
        self.assertEqual(turn['result']['kind'], 'partial')
        self.assertIn('Ольха', turn['result']['text'])
        self.assertNotIn('звоните координатору', turn['result']['text'])
        self.assertEqual(turn['stats']['stages']['verification']['calls'], 1)

    def test_no_model_never_substitutes_a_document_extract(self):
        turn = self.ask(None, 'Как подключить VPN?')
        self.assertEqual(turn['result']['kind'], 'missing')
        self.assertEqual(turn['result']['sources'], [])
        self.assertEqual(turn['stats']['stages']['understanding']['status'], 'unavailable')

    def test_unavailable_index_reports_search_failure(self):
        model = ScriptedModel([])
        with patch.object(self.workspace, 'active', side_effect=OSError):
            turn = self.ask(model, 'Как подключить VPN?')
        self.assertEqual(turn['result']['sources'], [])
        self.assertEqual(turn['stats']['stages']['search']['status'], 'error')
        self.assertEqual(model.calls, [])

    def test_draft_can_request_one_additional_read_before_publication(self):
        key = self.private('alice', 'Опись', 'Носитель хранится в ячейке Ольха.')
        followup = lookup('место хранения', scope='attached')

        def write(payload):
            self.assertFalse(payload['can_search'])
            return draft(block('Носитель хранится в ячейке Ольха.', payload['evidence'][0]['id']))

        model = ScriptedModel([draft(action='search', tools=[followup]), write, audit])
        turn = self.ask(model, 'Где хранится носитель?', selected=[key])
        self.assertEqual(turn['result']['kind'], 'answer')
        self.assertEqual(turn['stats']['stages']['search']['lookups'], 2)
        self.assertEqual(turn['stats']['attempts'], 3)

    def test_invented_or_unbound_proof_cannot_publish_block(self):
        evidence = {'id': 12, 'text': 'Уведомление отправляет координатор.'}
        blocks = [{'id': 1, 'kind': 'requirement', 'text': evidence['text'], 'sources': [evidence]}]
        for quote in ({'id': 12, 'text': 'Уведомление отправляет склад.'}, {'id': 33, 'text': evidence['text']}):
            verdicts = audit({'paragraphs': blocks})
            verdicts['verdicts'][0]['quotes'] = [quote]
            accepted, rejected = review_blocks(verdicts, blocks)
            self.assertEqual(accepted, [])
            self.assertEqual(rejected, ['invalid_proof'])

    def test_only_literal_direct_quote_from_draft_source_is_publishable(self):
        key = self.private('alice', 'Опись', 'Носитель хранится в ячейке Ольха.')

        def write(payload):
            return draft(block('Позвоните координатору.', payload['evidence'][0]['id']))

        for selected in ('Носитель хранится в ячейке Ольха.', 'Носитель хранится в ячейке Клён.'):
            def review(payload):
                verdicts = audit(payload)
                verdicts['verdicts'][0]['decision'] = 'unsupported'
                verdicts['direct_quote'] = {'id': payload['paragraphs'][0]['sources'][0]['id'], 'text': selected}
                return verdicts

            turn = self.ask(ScriptedModel([write, review]), 'Где хранится носитель?', selected=[key])
            if 'Ольха' in selected:
                self.assertEqual(turn['result']['delivery'], 'verified_quote')
                self.assertEqual(turn['result']['text'], selected)
            else:
                self.assertEqual(turn['result']['kind'], 'missing')
                self.assertFalse(turn['result']['sources'])

    def test_refs_numbers_and_unsupported_source_free_blocks_are_rejected(self):
        rows = self.workspace.active('ib', 'alice')
        book = Knowledge(rows, [], [r['ref'] for r in rows])
        book.fetch([lookup('VPN')])
        supported, rejected = candidate_blocks({'blocks': [
            block('Изменённый параметр 887413.', 1),
            block('Параметр из несуществующей ссылки.', 99),
            block('Инструкция без источника.'),
            block('Общее пояснение', 1, kind='explanation'),
        ]}, book)
        self.assertEqual(supported, [])
        self.assertEqual(len(rejected), 4)

    def test_paraphrase_cannot_turn_actor_into_recipient(self):
        support = [(None, 'Для выдачи техник показывает карточку 604.')]
        self.assertTrue(backed_text('Техник показывает карточку 604.', support))
        self.assertFalse(backed_text('При передаче технику показывают карточку 604.', support))

    def test_duplicate_or_missing_review_cannot_publish_block(self):
        blocks = [{'id': 1, 'text': 'а'}, {'id': 2, 'text': 'б'}]
        verdict = {'id': 1, 'basis': 'Проверено по источнику и запросу.', 'decision': 'ok'}
        accepted, rejected = review_blocks({'verdicts': [verdict, verdict]}, blocks)
        self.assertEqual(accepted, [])
        self.assertEqual(rejected, ['missing_verdict', 'missing_verdict'])

    def test_stale_history_is_not_given_to_the_model(self):
        history = [{'question': 'What is private?', 'result': {'kind': 'answer', 'text': 'hidden',
                    'sources': [{'ref': 'removed@1#first'}]}}]
        self.assertEqual(dialogue_context(history, {}), ([], []))

    def test_social_and_outside_do_not_need_a_model_verification_call(self):
        model = ScriptedModel([draft(action='social'), draft(action='outside')])
        turn = self.ask(model, 'Здравствуйте')
        self.assertEqual(turn['result']['kind'], 'conversation')
        self.assertEqual(turn['stats']['attempts'], 1)
        other = self.ask(model, 'Порекомендуй рецепт торта')
        self.assertEqual(other['result']['kind'], 'refused')
        self.assertEqual(other['stats']['attempts'], 1)
        self.assertFalse(other['result']['sources'])

    def test_catalogue_reads_visible_titles_only(self):
        self.private('bob', 'Закрытый раздел Барс', 'Это чужой файл.')
        self.private('alice', 'Личное дежурство', 'Доступ к дежурству.')
        model = ScriptedModel([draft(action='catalog', tools=[lookup('Личное дежурство', kind='catalog')])])
        turn = self.ask(model, 'Какие есть документы?')
        self.assertEqual(turn['result']['kind'], 'catalog')
        self.assertNotIn('Барс', turn['result']['text'])
        self.assertEqual(turn['result']['sources'][0]['quote'], 'Доступ к дежурству.')

    def test_external_provider_receives_no_private_attachment(self):
        key = self.private('alice', 'Личная опись', 'Доступ к описи.')
        model = ScriptedModel([], provider='gigachat')
        turn = self.ask(model, 'Что есть в файле?', selected=[key])
        self.assertEqual(turn['result']['kind'], 'refused')
        self.assertEqual(model.calls, [])
