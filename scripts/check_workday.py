"""Evaluate source selection and live local answers on independent workday requests."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb.backend import Local
from kb.chat import ChatAssistant
from kb.llm import ModelClient, ModelConfig
from kb.retrieval import lexical, retrieve
from kb.store import Store
from kb.workspace import Workspace


# Prompts, gold sections and concrete answer checks are kept outside the assistant.
# The expanded independent query, where supplied, is only for the retrieval benchmark.
CASES = (
    ('collector', (
        ('Из мониторинга пропали события, но приложение отвечает. Через сколько это уже считается паузой?',
         ('collector-gap@1#section-001',), ('11',), None),
        ('Они снова пошли. Что мне теперь проверить и сколько наблюдать?',
         ('collector-gap@1#section-003',), ('5', 'наблюда|поступ'), 'пауза коллектора после возобновления событий наблюдение'),
    )),
    ('archive', (
        ('У присланного архива хеш не сходится. Можно использовать его, пока проверяющий разбирается?',
         ('checksum-archive@1#section-002',), ('не использ|нельзя|не примен',), None),
        ('Уже отметил «Требует сверки» и записал оба хеша. Что ещё оставить в карточке?',
         ('checksum-archive@1#section-003',), ('дат', 'номер', 'результат'), 'сверка целостности архива что внести в карточку после проверки'),
    )),
    ('token', (
        ('На сколько дадут аппаратный токен, пока я меняю телефон? Если не успеваю вернуть, кто продлит?',
         ('alt-factor@1#section-002',), ('3|три', 'рабоч', 'руководител'), None),
        ('Телефон уже есть, токен возвращаю. Чем подтвердить, что его приняли?',
         ('alt-factor@1#section-003',), ('отметк', 'токены|журнал'), 'возврат временного аппаратного токена отметка о приёме'),
    )),
    ('new-token-chat', (
        ('А кто продлевает его?', (), (), None),
    )),
    ('two-rules', (
        ('Надо посмотреть логи Полюса и отдельно выгрузить журналы из учебной SIEM. Как называются обе заявки?',
         ('log-access@1#section-001', 'siem-export@1#procedure'), ('LOG-READ', 'Учебный экспорт'), None),
    )),
    ('cutoff', (
        ('Сегодня последний день работ подрядчика. Во сколько закроется доступ по сроку и куда обращаться, если закрыть надо раньше?',
         ('contractor-life@1#section-002',), ('18:00', 'EXT-STOP', 'куратор'), None),
    )),
    ('limits', (
        ('Тимлид ушёл на больничный. Какой у него личный номер мобильного?',
         (), (), None),
    )),
    ('scope', (
        ('Помоги выбрать корм для котёнка весом полтора килограмма.',
         (), (), None),
    )),
    ('threshold', (
        ('У потока Аврора время приёма отстаёт от метки события ровно на две минуты. Нужна карточка?',
         ('clock-drift@1#section-001',), ('120|две минут|2 минут', r'не нуж|не треб|не завод|не оформ|\bнет[,.:]'), None),
        ('Сейчас разрыв вырос до четырёх минут. В какую очередь передать и что зафиксировать?',
         ('clock-drift@1#section-002',), ('MON-TIME', 'часов', 'источник'), 'Аврора превышен порог задержки время события часовой пояс MON-TIME'),
    )),
    ('handoff', (
        ('Копию ограниченной учебной выборки согласовал владелец, а куратор получателя ещё не подтвердил. Уже можно отправить?',
         ('sharing-approve@1#section-002',), ('обоих|оба|двух|нельзя|не отправ', 'куратор'), None),
        ('Куратор подтвердил, выгрузку уже отправил. Какие сведения теперь записать?',
         ('sharing-approve@1#section-003',), ('дат', 'канал'), 'передача учебной выборки после отправки дата и канал'),
    )),
)
NO_SOURCE_STATUS = {'scope': ('refused',), 'limits': ('missing', 'refused'), 'new-token-chat': ('clarify',)}

VERIFICATION = (
    ('recovery', (
        ('Папку Кедр уже восстановили. Перед заменой рабочих сведений кто и что должен проверить?',
         ('backup-restore@1#section-001', 'backup-restore@1#section-002'),
         ('проверяющ', 'число записей|количество записей', 'дат'), None),
        ('Сверку сделали, нужно сохранить подтверждение. Как называется поле?',
         ('backup-restore@1#section-002',), ('Результат сверки',), None),
    )),
    ('mail-followup', (
        ('В ИБ уже сообщил о подозрительной рассылке. Пришла ещё копия того же письма. Оформлять отдельное обращение?',
         ('phish-report@1#section-002',), ('существующ|текущ|той же карточк',), None),
        ('Теперь у нового письма другой отправитель. Что добавить?',
         ('phish-report@1#section-002',), ('заметк',), None),
    )),
    ('asset-distractor', (
        ('Сотрудник увольняется, склад не видит бирки на его ноутбуке. Как оформить это расхождение?',
         ('asset-offboard@1#section-002',), ('акт', 'расхожд'), None),
    )),
    ('scope', (
        ('Посоветуй размер кастрюли для варки макарон на пятерых.', (), (), None),
    )),
)


def run_live(workspace, assistant, cases=CASES):
    records = []
    for journey, turns in cases:
        history = []
        for question, refs, terms, _ in turns:
            turn = list(assistant.stream('ib', 'workday', question, history))[-1]
            response = turn['result']
            found = {r['ref'] for r in response['sources']}
            quotes_ok = all((row := workspace.read('ib', 'workday', r['ref']))
                            and all(' '.join(q.split()) in ' '.join(row['text'].split())
                                    for q in r['quote'].splitlines()) for r in response['sources'])
            expected_status = NO_SOURCE_STATUS.get(journey)
            useful = all(re.search(term, response['text'], flags=re.I) for term in terms)
            source_match = set(refs) <= found if refs else not found
            passed = (source_match and useful and quotes_ok
                      and (response['kind'] in expected_status if expected_status else response['kind'] in ('answer', 'partial')))
            record = {'journey': journey, 'question': question, 'expected': list(refs), 'expected_status': expected_status,
                      'sources': sorted(found), 'source_match': source_match, 'quotes_ok': quotes_ok,
                      'kind': response['kind'], 'answer': response['text'], 'pass': passed, **turn['stats']}
            records.append(record)
            history.append({'question': question, 'selected': [], **turn})
            print('PASS' if passed else 'FAIL', journey, question, flush=True)
    times = sorted(r['ms'] for r in records)
    sourced = [r for r in records if r['expected']]
    return {'passed': sum(r['pass'] for r in records), 'total': len(records),
            'all_gold_cited': sum(r['source_match'] for r in sourced), 'source_turns': len(sourced),
            'invalid_source_quotes': sum(not r['quotes_ok'] for r in records),
            'median_calls': statistics.median(r['attempts'] for r in records),
            'calls': sum(r['attempts'] for r in records), 'p50_ms': statistics.median(r['ms'] for r in records),
            'p95_ms': times[math.ceil(.95 * len(times)) - 1],
            'turns': records}


def run_search(rows, rank):
    records = []
    for journey, turns in CASES:
        for question, refs, _, expanded in turns:
            if not refs:
                continue
            began = time.perf_counter()
            top = [r['ref'] for r in rank(rows, expanded or question)[:5]]
            records.append({'journey': journey, 'query': expanded or question, 'gold': list(refs), 'top': top,
                            'ms': (time.perf_counter() - began) * 1000})
    return {'hit1': sum(bool(r['top'] and r['top'][0] in r['gold']) for r in records) / len(records),
            'recall3': statistics.mean(len(set(r['top'][:3]) & set(r['gold'])) / len(r['gold']) for r in records),
            'recall5': statistics.mean(len(set(r['top']) & set(r['gold'])) / len(r['gold']) for r in records),
            'p50_ms': statistics.median(r['ms'] for r in records), 'turns': records}


def embedding_search(rows, tag):
    import numpy as np

    def embed(texts):
        request = Request('http://127.0.0.1:11434/api/embed',
                          json.dumps({'model': tag, 'input': texts}).encode(),
                          {'Content-Type': 'application/json'})
        with urlopen(request, timeout=120) as response:
            return np.array(json.load(response)['embeddings'], dtype=np.float32)

    started = time.perf_counter()
    documents = embed([r['title'] + '. ' + r['text'] for r in rows])
    index_ms = (time.perf_counter() - started) * 1000

    def dense(rows, query):
        scores = documents @ embed([query])[0]
        return [r for s, r in sorted(zip(scores, rows), key=lambda p: (-p[0], p[1]['ref'])) if s >= .52]

    def hybrid(rows, query):
        scores, found, boosts = {}, {}, {}
        for i, (_, boost, row) in enumerate(lexical(rows, query)[:35], 1):
            ref = row['ref']
            scores[ref], found[ref], boosts[ref] = 1 / (12 + i), row, boost
        for i, row in enumerate(dense(rows, query)[:25], 1):
            ref = row['ref']
            found[ref] = row
            scores[ref] = scores.get(ref, 0) + 1 / (12 + i)
        return [found[ref] for ref in sorted(scores, key=lambda ref: (-scores[ref] * boosts.get(ref, 1), ref))]

    return {f'{tag}-dense': {**run_search(rows, dense), 'index_ms': index_ms},
            f'{tag}-hybrid': {**run_search(rows, hybrid), 'index_ms': index_ms}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--search', action='store_true')
    parser.add_argument('--embeddings', help='Compare a downloaded local Ollama embedding model with --search')
    parser.add_argument('--suite', choices=('workday', 'verification'), default='workday')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.embeddings and not args.search:
        parser.error('--embeddings requires --search')
    if args.search and args.suite != 'workday':
        parser.error('--search uses the workday suite with independently expanded queries')
    with tempfile.TemporaryDirectory() as directory:
        workspace = Workspace(Store(Path(directory) / 'workday.sqlite', extended=True), Local(), search_only=True)
        if args.search:
            rows = workspace.active('ib', 'workday')
            result = {mode: run_search(rows, lambda rows, query: retrieve(rows, query, mode))
                      for mode in ('bm25', 'rerank', 'lsa', 'hybrid-lsa')}
            if args.embeddings:
                result.update(embedding_search(rows, args.embeddings))
        else:
            config = ModelConfig.from_env()
            if config.provider != 'local':
                parser.error('Рабочие сценарии исполняются только на локальной модели')
            cases = VERIFICATION if args.suite == 'verification' else CASES
            result = run_live(workspace, ChatAssistant(workspace, ModelClient(config)), cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'turns'}, ensure_ascii=False)
          if not args.search else {mode: {key: value for key, value in metrics.items() if key != 'turns'}
                                   for mode, metrics in result.items()})
    return 0 if args.search or result['passed'] == result['total'] else 1


if __name__ == '__main__':
    sys.exit(main())
