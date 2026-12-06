"""Holdout for actual local models. Synthetic documents are imported at runtime."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kb.backend import Local
from kb.chat import ChatAssistant
from kb.importer import import_document
from kb.llm import ModelClient, ModelConfig
from kb.store import Store
from kb.workspace import Workspace, doc_key

FILES = {
    'rota': ('Дежурство стенда Иней', '''# Передача сбоя
Алексей Морозов — основной ответственный за стенд Иней.
Если Алексей Морозов недоступен, сообщите о сбое резервному ответственному Ирине Волковой.
Если ни основной, ни резервный ответственный недоступен, инструкция не устанавливает дальнейшего адресата.

## Проверка журнала
Раз в неделю журнал сверяет отдел эксплуатации.
'''),
    'night': ('Смена комплекса Орион', '''# Внеплановая остановка
Никита Рябов — основной ответственный за комплекс Орион.
В случае отсутствия Никиты Рябова сообщение передают запасному ответственному Ольге Крыловой.

## Осмотр оборудования
Дежурный электрик проверяет индикаторы в 19:45. Осмотр записывается в журнал.
'''),
    'sample': ('Порядок передачи проб «Вереск»', '''# Выдача проб
Пробу «Вереск» получает только техник смены. Для выдачи техник показывает карточку 604.
Приём завершается до 17:30. Без карточки выдача запрещена.
'''),
    'cold': ('Условия хранения проб «Вереск»', '''# Хранение
Пробу «Вереск» хранят в ячейке «Ольха» при 6 градусах Цельсия.
При передаче отметку в журнале заверяет лаборант. Ячейку опечатывают после осмотра.
'''),
}

# Required answer groups, prohibited text and source sets act as mechanical
# regressions. Read the actual prose before asserting semantic correctness.
CASES = (
    ('rotation', ('rota',), (
        ('На стенде сбой. Кто ведёт его по инструкции?', ('Морозов',), ('Волков', 'журнал'), ('rota',)),
        ('А если он недоступен?', ('Волков',), ('журнал',), ('rota',)),
        ('Она тоже недоступна. Кто тогда следующий?', ('не указан|не устанавлива|не предусмотр|нет сведений|нет дальнейш|не описан|не назван|не уточн',),
         ('обратитесь к Алексею', 'обратитесь к Ирине', 'отдел эксплуатации', 'проверка журнала'), ('rota',)),
    )),
    ('correction', ('rota',), (
        ('Поправь свой последний ответ. По этому документу Алексей был резервным или основным? Назови также второго человека.', ('основн', 'Морозов', 'Волков', 'резервн'), ('журнал',), ('rota',)),
    )),
    ('composition', ('sample','cold'), (
        ('По двум файлам составь одну памятку: кто может забрать пробу, что показать, где и при какой температуре её хранить? Куда звонить после закрытия?', ('техник', '604', 'Ольх', '6', 'не указан|не привед|нет сведений|не наш|нет подтвержд|не описан|нет информац'), ('Морозов',), ('sample','cold')),
        ('Если карточки нет, всё равно можно её выдать? Ответь кратко.', ('запрещ|нельзя|не допуска|не выда',), ('Морозов', 'Ольха'), ('sample',)),
    )),
    ('catalogue', (), (
        ('Какие документы есть в базе? Покажи несколько названий из доступной мне библиотеки.', ('документ',), ('Закрытый тестовый каталог',), ()),
    )),
)


EXTRA_CASES = (
    ('no-escalation', ('night',), (
        ('Случилась остановка комплекса Орион, кто основной ответственный?', ('Рябов',), ('19:45',), ('night',)),
        ('Он отсутствует, кому передать сообщение?', ('Крылов',), ('19:45',), ('night',)),
        ('Её тоже нет. Кому передавать дальше?', ('не нашёл|не указано|нет сведений|нет подтвержд|не предусмотр|не установлен',),
         ('дежурный электрик', '19:45', 'передайте Никите', 'передайте Ольге'), None),
    )),
)


def upload(store, owner, tag, role='ib', private_title=None, *, documents=FILES):
    title, content = documents[tag]
    name = tag + '.md'
    raw = content.encode()
    doc = import_document(name, raw, {'id': tag, 'rule': tag, 'title': private_title or title,
        'version': 1, 'priority': 40, 'roles': [role], 'area': 'practice', 'contact': 'Автор'})
    return store.upload_private(owner, role, doc, name, raw) + '@1'


def verify_turn(result, workspace, owner, required, prohibited, keys):
    body = result['text'].casefold()
    refs = {doc_key(s) for s in result['sources']}
    quotes_ok = all((row := workspace.read('ib', owner, s['ref'])) and
                    all(' '.join(q.split()) in ' '.join(row['text'].split())
                        for q in s['quote'].splitlines()) for s in result['sources'])
    refs_ok = not refs if keys is None else refs == keys if keys else bool(refs)
    passed = (refs_ok and quotes_ok and
              all(any(x in body for x in group.casefold().split('|')) for group in required) and
              not any(x.casefold() in body for x in prohibited))
    return passed, sorted(refs), quotes_ok


def seed_wrong(workspace, owner, key):
    row = workspace.context('ib', owner, None, [key])[0]
    return {'question': 'Кто резервный ответственный?', 'selected': [key],
            'result': {'kind': 'answer', 'text': 'Алексей Морозов — резервный ответственный.',
                       'sources': [row]}}


def run(config, groups, output, documents=FILES, scenarios=CASES + EXTRA_CASES):
    owner = 'dialogue-fixture'
    with tempfile.TemporaryDirectory() as d:
        store = Store(Path(d) / 'qa.sqlite', extended=True)
        workspace = Workspace(store, Local(), search_only=True)
        assistant = ChatAssistant(workspace, ModelClient(config))
        tags = {tag: upload(store, owner, tag, documents=documents) for tag in documents}
        foreign = upload(store, 'another-owner', 'rota', private_title='Закрытый тестовый каталог')
        records = []
        for journey, selection, turns in scenarios:
            if groups and journey not in groups:
                continue
            chosen = [tags[tag] for tag in selection]
            history = [seed_wrong(workspace, owner, tags['rota'])] if journey == 'correction' else []
            for question, required, prohibited, expected in turns:
                final = list(assistant.stream('ib', owner, question, history, chosen))[-1]
                result = final['result']
                passed, refs, quotes_ok = verify_turn(result, workspace, owner, required, prohibited, {tags[t] for t in expected} if expected is not None else None)
                if journey == 'correction':
                    passed &= result['kind'] == 'answer' and bool(re.search(r'ошиб|исправ|перепровер', result['text'], re.I))
                if journey == 'composition':
                    passed &= not re.search(r'технику показыва|покажите технику|карточку предъявляют технику',
                                            result['text'], re.I)
                if journey == 'catalogue':
                    titles = {r['title'] for r in workspace.documents('ib', owner)}
                    passed &= result['kind'] == 'catalog' and any(title in result['text'] for title in titles)
                if journey == 'rotation' and history:
                    # Reject a recommendation to use either unavailable person at the last turn.
                    if len(history) == 2:
                        passed &= not re.search(
                            r'\b(?:пишите|обращайтесь|сообщите|свяжитесь)\s+(?:к\s+|с\s+)?(?:алексе\w*|ирин\w*)',
                            result['text'], re.I)
                record = {'journey': journey, 'question': question, 'pass': passed, 'answer': result['text'],
                          'kind': result['kind'], 'refs': refs, 'quotes_ok': quotes_ok, **final['stats']}
                records.append(record)
                history.append({'question': question, 'selected': chosen, **final})
                print('PASS' if passed else 'FAIL', journey, question, result['text'], flush=True)
        acl = not workspace.context('ib', owner, None, [foreign])
        if not groups or 'catalogue' in groups:
            acl &= all(foreign not in t['refs'] for t in records)
        times = sorted(r['ms'] for r in records)
        try:
            with urlopen(config.base_url.removesuffix('/v1') + '/api/ps', timeout=4) as connection:
                models = json.load(connection)['models']
            runtime = [{k: m[k] for k in ('name','size','size_vram','context_length') if k in m}
                       for m in models if m.get('name') == config.model]
        except (OSError, KeyError, ValueError):
            runtime = []
        report = {'model': config.model, 'model_runtime': runtime, 'passed': sum(t['pass'] for t in records),
                  'total': len(records), 'acl': acl, 'p50_ms': statistics.median(times),
                  'p95_ms': times[math.ceil(0.95 * len(times)) - 1],
                  'delivery': dict(Counter(t['delivery'] for t in records)), 'turns': records}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({key: value for key, value in report.items() if key != 'turns'}, ensure_ascii=False))
        return 0 if all(r['pass'] for r in records) and acl else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journey', action='append')
    parser.add_argument('--suite', choices=('regression', 'independent', 'holdout'), default='regression')
    parser.add_argument('--out', type=Path, default=Path('.local/dialogue-quality.json'))
    args = parser.parse_args()
    config = ModelConfig.from_env()
    if config.provider != 'local':
        parser.error('Реальный прогон личных документов доступен только на локальной модели')
    documents, scenarios = FILES, CASES + EXTRA_CASES
    if args.suite == 'independent':
        from scripts.dialogue_scenarios import DOCUMENTS, SCENARIOS
        documents, scenarios = DOCUMENTS, SCENARIOS
    elif args.suite == 'holdout':
        from scripts.dialogue_scenarios import HOLDOUT_DOCUMENTS, HOLDOUT_SCENARIOS
        documents, scenarios = HOLDOUT_DOCUMENTS, HOLDOUT_SCENARIOS
    if set(args.journey or ()) - {name for name, _, _ in scenarios}:
        parser.error('Неизвестный сценарий для выбранного набора')
    return run(config, args.journey, args.out, documents, scenarios)


if __name__ == '__main__':
    sys.exit(main())
