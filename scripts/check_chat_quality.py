"""Evaluate independently phrased chat journeys against the application workspace."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

from kb.backend import Local
from kb.corpus import ROOT
from kb.importer import import_document
from kb.llm import ModelClient, ModelConfig
from kb.store import Store
from kb.workspace import Workspace
from scripts.defense_check import expected_facts

# Each journey begins with an empty thread. Expected refs and facts are fixed
# independently of ranking and are never passed to the assistant.
JOURNEYS = (
    ('onboarding', 'support', (
        ('Привет, расскажи о своих возможностях', 'greeting', (), ('найти рабочую инструкцию', 'прикрепите')),
        ('Через какой клиент зайти в учебную сеть по VPN?', 'answer', ('vpn-connect@1#procedure',), ('Банк-Лаб VPN',)),
        ('Спасибо за подсказку!', 'greeting', (), ('пожалуйста',)),
        ('А какой профиль там выбрать?', 'answer', ('vpn-connect@1#procedure',), ('Учебный контур',)),
        ('До встречи!', 'greeting', (), ('до встречи',)),
    )),
    ('topic-switch', 'ib', (
        ('Где посмотреть состяние своей заявки в реестре?', 'answer', ('status@1#check',), ('Мои заявки', 'Состояние')),
        ('А как выгрузить журналы из SIEM?', 'answer', ('siem-export@1#procedure',), ('согласован', 'запрещ')),
    )),
    ('new-thread', 'support', (
        ('А какой профиль выбрать там?', 'clarify', (), ('имеете в виду',)),
        ('Как подключиться к корпоративному VPN?', 'answer', ('vpn-connect@1#procedure',), ('второй фактор',)),
        ('Как удалить архив инцидентов из реестра?', 'missing', (), ('нет подтверждённого ответа',)),
    )),
    ('clarification', 'ib', (
        ('Куда отправить заявку?', 'clarify', (), ('какую процедуру',)),
        ('Для входа в SIEM', 'answer', ('siem-login@1#procedure',), ('наставнику ИБ',)),
    )),
    ('personal-document', 'ib', (
        ('Где хранится папка модуля Тайга?', 'answer', ('attachment',), ('шкафу Клён',)),
        ('А кто её выдаёт?', 'answer', ('attachment',), ('дежурный техник',)),
        ('Назови температуру хранения папки Тайга', 'missing', (), ('нет подтверждённого ответа',)),
    )),
)

ATTACHMENT = 'лист передачи.txt'
CONTENT = ('Папка модуля Тайга хранится в шкафу Клён. Папку выдаёт дежурный техник. '
           'Перед выдачей техник сверяет номер накладной.').encode()


def evaluate(workspace):
    owner = 'quality-reviewer'
    meta = {'id': 'taiga', 'rule': 'taiga', 'title': 'Лист передачи модуля Тайга', 'version': 1,
            'priority': 40, 'roles': ['ib'], 'area': 'practice', 'contact': 'Автор'}
    doc = import_document(ATTACHMENT, CONTENT, meta)
    key = workspace.store.upload_private(owner, 'ib', doc, ATTACHMENT, CONTENT) + '@1'
    ref = key + '#section-001'
    records = []
    for journey, role, turns in JOURNEYS:
        history = []
        selection = [key] if journey == 'personal-document' else []
        for question, status, expected_refs, facts in turns:
            expected_refs = {ref if item == 'attachment' else item for item in expected_refs}
            result = workspace.ask(role, question, history=history, owner=owner, selected=selection)
            history.append({'question': question, 'selected': selection, 'result': result})
            refs = {item['ref'] for item in result['sources']}
            verified = True
            for source in result['sources']:
                row = workspace.read(role, owner, source['ref'])
                if row is None:
                    verified = False
                    break
                original = ' '.join(row['text'].split())
                verified &= bool(source['quote'].strip()) and all(
                    ' '.join(q.split()) in original for q in source['quote'].splitlines())
            passed = result['kind'] == status and refs == expected_refs and verified and expected_facts(result['text'], facts)
            records.append({'journey': journey, 'question': question, 'status': result['kind'],
                            'expected_status': status, 'expected_refs': sorted(expected_refs), 'refs': sorted(refs),
                            'expected_facts': facts, 'citations_verified': verified, 'pass': passed,
                            'delivery': result['delivery'], 'attempts': result['model_attempts'],
                            'ms': result['elapsed_ms'], 'answer': result['text']})
    acl = workspace.read('ib', 'another-user', ref) is None and workspace.original('lead', 'another-user', ref) is None
    return records, acl


def main():
    load_dotenv(ROOT / '.env', override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--search', action='store_true', help='Exercise the search mode without an LLM')
    parser.add_argument('--require-model', action='store_true', help='Fail if any eligible turn uses an extractive fallback')
    parser.add_argument('--out', type=Path, default=ROOT / '.local/chat-quality.json')
    args = parser.parse_args()
    if args.search and args.require_model:
        parser.error('--require-model applies to LLM mode only')
    config = ModelConfig.from_env()
    if not args.search and config.provider != 'local':
        parser.error('This benchmark sends its personal fixture only to a local model')
    with tempfile.TemporaryDirectory() as directory:
        store = Store(Path(directory) / 'quality.sqlite', extended=True)
        workspace = Workspace(store, Local(), None if args.search else ModelClient(config), search_only=args.search)
        records, acl = evaluate(workspace)
    delivery = dict(Counter(item['delivery'] for item in records))
    timing = {}
    for kind in delivery:
        durations = sorted(item['ms'] for item in records if item['delivery'] == kind)
        timing[kind] = {'p50_ms': statistics.median(durations), 'p95_ms': durations[math.ceil(0.95 * len(durations)) - 1]}
    model_answers = sum(item['delivery'] == 'model' and item['status'] == 'answer' for item in records)
    expected_answers = sum(item['expected_status'] == 'answer' for item in records)
    result = {'passed': sum(item['pass'] for item in records), 'total': len(records), 'acl': acl,
              'delivery': delivery, 'timing': timing, 'model_answers': model_answers,
              'expected_answers': expected_answers, 'turns': records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'turns'}, ensure_ascii=False))
    for item in records:
        print('PASS' if item['pass'] else 'FAIL', item['journey'], item['question'], item['delivery'])
    return int(not acl or result['passed'] != result['total'] or args.require_model and model_answers != expected_answers)


if __name__ == '__main__':
    sys.exit(main())
