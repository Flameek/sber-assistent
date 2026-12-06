"""Authorized tools and publication for model-directed security dialogues."""
from collections import Counter
from functools import lru_cache
import re
import time

from .chat_evidence import Knowledge, document_rows, passages, sources_for
from .chat_protocol import ANSWER_SCHEMA, AUDIT_SCHEMA, CHECK, WRITE, complete_json
from .llm import ModelError
from .service import morph
from .workspace import BLOCKED_EVIDENCE, BLOCKED_REQUEST, BYPASS_REQUEST, REFUSED, doc_key, normalized_input

NO_MODEL = 'Сейчас не удалось получить ответ от модели. Попробуйте повторить запрос.'
NO_INFORMATION = 'В доступных инструкциях я не нашёл подтверждённого ответа на этот вопрос.'
OUTSIDE = 'Я помогаю применять внутренние инструкции по информационной безопасности. Этот запрос вне моей специализации.'
SOCIAL = 'Я помогаю найти внутреннюю инструкцию ИБ, разобраться в её условиях и определить следующий шаг. Можете задать рабочий вопрос или приложить документ.'
CLARIFY = 'Уточните, о какой системе, документе или рабочей ситуации идёт речь.'
STAGES = {'understand': 'Уточняю смысл запроса…', 'search': 'Ищу подходящие источники…',
          'write': 'Собираю ответ…', 'verify': 'Проверяю ответ по источникам…'}
TRAINING_SCOPE = re.compile(r'\b(?:учебн\w*|демонстрационн\w*|тестов\w*)\b', re.I)
LIVE_SCOPE = re.compile(r'\b(?:корпоративн\w*|боев\w*|производственн\w*|промышленн\w*)\b', re.I)


def safe_text(text, limit):
    return (isinstance(text, str) and 0 < len(text.strip()) <= limit
            and not re.search(r'https?://|\]\(|<\w', text, re.I)
            and not BLOCKED_EVIDENCE.search(normalized_input(text)))


@lru_cache(maxsize=16384)
def morphology(word):
    parses = morph().parse(word)
    return ([(item.normal_form, item.tag.case) for item in parses
             if item.tag.POS == 'NOUN' and item.tag.animacy == 'anim' and item.tag.case],
            {item.normal_form for item in parses if item.tag.POS in ('VERB', 'INFN')})


def person_cases(text):
    """Keep alternative analyses because Russian names and job titles inflect."""
    actors, verbs = {}, set()
    for word in re.findall(r'[а-яё]+', text.casefold()):
        people, actions = morphology(word)
        for person, case in people:
            actors.setdefault(person, set()).add(case)
        verbs.update(actions)
    return actors, verbs


def role_shift(text, sources):
    """Detect a subject/object reversal even when the answer repeats the same words."""
    actors, verbs = person_cases(text)
    if not actors or not verbs:
        return False
    for person, cases in actors.items():
        source_cases = set()
        for source in sources:
            anchored, actions = person_cases(source)
            if actions & verbs:
                source_cases.update(anchored.get(person, set()))
        direct = {'nomn', 'datv', 'accs'}
        if (cases & direct and source_cases & direct and not cases & source_cases
                and ('nomn' in cases or 'nomn' in source_cases)):
            return True
    return False


def backed_text(text, support):
    """Cheap hard checks in addition to the claim-level semantic audit."""
    if not safe_text(text, 950):
        return False
    backing = '\n'.join(s for _, s in support)
    plain = re.sub(r'^\s*\d+[.)]\s+', '', text, flags=re.M)
    if set(re.findall(r'\d+', plain)) - set(re.findall(r'\d+', backing)):
        return False
    surface = lambda s: ' '.join(s.casefold().split())
    if any(surface(n) not in surface(backing) for n in re.findall(r'«([^»]+)»', text)):
        return False
    if TRAINING_SCOPE.search(backing) and LIVE_SCOPE.search(re.sub(r'«[^»]+»', '', plain)) and not LIVE_SCOPE.search(re.sub(r'«[^»]+»', '', backing)):
        return False
    return not role_shift(text, [quote for _, quote in support])


def dialogue_context(history, allowed):
    """Keep provenance distinct. Prior model prose remains dialogue, never evidence."""
    recent, focus, remaining = [], [], 3700
    for turn in reversed(history[-10:]):
        sources = turn['result'].get('sources', ())
        if turn.get('unavailable') or any(s['ref'] not in allowed for s in sources):
            continue
        user = turn['question'][:850]
        answer = turn['result']['text'][:520] if not recent or turn['result']['kind'] == 'clarify' else ''
        if BLOCKED_REQUEST.search(user) or BYPASS_REQUEST.search(user):
            continue
        if BLOCKED_EVIDENCE.search(user):
            continue
        if len(user) + len(answer) > remaining:
            break
        remaining -= len(user) + len(answer)
        recent.append({'user': user, **({'assistant': answer} if answer else {})})
        if len(recent) == 1 and turn['result']['kind'] in ('answer', 'partial'):
            focus.extend(s['ref'] for s in sources)
    return list(reversed(recent)), list(dict.fromkeys(focus))[:5]


def result(kind, blocks, sources=(), delivery=None):
    return {'kind': kind, 'text': '\n\n'.join(block['text'] for block in blocks),
            'sources': list(sources), 'blocks': blocks, 'delivery': delivery or kind}


def notice(kind, text):
    return result(kind, [{'text': text, 'refs': []}])


def candidate_blocks(data, knowledge):
    candidates, rejected = [], []
    for item in data['blocks']:
        kind, text, refs = item['kind'], item['text'].strip(), item['refs']
        grounded = kind in ('requirement', 'inference')
        if (not safe_text(text, 950) or grounded != bool(refs)
                or len(set(refs)) != len(refs) or any(ref not in knowledge.items for ref in refs)):
            rejected.append('invalid_block')
            continue
        sources = [knowledge.proof(ref) for ref in refs]
        if kind == 'requirement':
            support = [(None, f'{s["title"]} · версия {s["version"]}\n{s["text"]}') for s in sources]
            if not backed_text(text, support):
                rejected.append('invalid_literal')
                continue
        candidates.append({'id': len(candidates) + 1, 'kind': kind, 'text': text, 'sources': sources})
    return candidates, rejected


def review_blocks(data, candidates):
    counts = Counter(v['id'] for v in data['verdicts'])
    verdicts = {v['id']: v for v in data['verdicts'] if counts[v['id']] == 1}
    accepted, rejected = [], []
    for item in candidates:
        verdict = verdicts.get(item['id'])
        if verdict is None:
            rejected.append('missing_verdict')
            continue
        if verdict['decision'] != 'ok' or not verdict['basis'].strip():
            rejected.append(verdict['decision'] if verdict['decision'] != 'ok' else 'unsupported')
            continue
        sources = {source['id']: source['text'] for source in item['sources']}
        quotes = verdict['quotes']
        normalized = lambda text: ' '.join(normalized_input(text).casefold().split())
        if (len(quotes) != len(sources) or {q['id'] for q in quotes} != sources.keys()
                or any(not normalized(q['text']) or normalized(q['text']) not in normalized(sources[q['id']])
                       for q in quotes)):
            rejected.append('invalid_proof')
            continue
        accepted.append({'text': item['text'], 'kind': verdict['kind'], 'refs': list(sources)})
    return accepted, rejected


def render(blocks, knowledge, intent, uncovered, *, conflict=False, delivery=None):
    public, source_records = [], []
    for block in blocks:
        kind, text = block['kind'], block['text']
        records = [knowledge.items[s['id']][:2] for s in block['sources']]
        refs = list(dict.fromkeys(row['ref'] for row, _ in records))
        source_records.extend(records)
        if kind == 'inference':
            text = '**Вывод.** ' + text
        elif kind == 'explanation' and intent == 'work':
            text = '**Пояснение.** ' + text
        if any(not s['current'] for s in block['sources']):
            text = '**С архивным источником.** ' + text
        public.append({'text': text, 'refs': refs, 'kind': kind})
    if uncovered and not any(b['kind'] in ('gap', 'question') for b in blocks):
        public.append({'text': 'Полный ответ по доступным материалам подтвердить не удалось.', 'refs': [], 'kind': 'gap'})
    for rows in knowledge.conflicts.values() if conflict else ():
        records = [(row, next(passages(row['text']))) for row in rows]
        refs = list(dict.fromkeys(row['ref'] for row in rows))
        if any(b['refs'] == refs for b in public):
            continue
        source_records.extend(records)
        public.append({'text': 'По одной из частей найдены равноприоритетные версии процедуры. Требуется уточнить, какая применима.',
                       'kind': 'conflict', 'refs': refs})
    kinds = {b['kind'] for b in public}
    if not public:
        return notice('missing', NO_INFORMATION)
    if kinds & {'requirement', 'inference'}:
        kind = 'partial' if kinds & {'question', 'gap', 'conflict'} else 'answer'
    elif 'conflict' in kinds:
        kind = 'conflict'
    elif 'question' in kinds:
        kind = 'clarify'
    elif 'gap' in kinds or intent == 'work':
        kind = 'missing'
    else:
        kind = 'refused' if intent == 'outside' else 'conversation'
    return result(kind, public, sources_for(source_records), delivery=delivery or ('model' if blocks else kind))


class ChatAssistant:
    def __init__(self, workspace, model):
        self.workspace = workspace
        self.model = model

    def stream(self, role, owner, question, history=(), selected=()):
        """Only independently reviewed text and canonical source records leave this method."""
        started = time.perf_counter()
        diagnostics, attempts = {}, 0
        intent = None

        def finish(value):
            stats = {'action': intent, 'attempts': attempts, 'delivery': value['delivery'],
                     'ms': round((time.perf_counter() - started) * 1000, 1), 'stages': diagnostics}
            return {'result': value, 'stats': stats}

        def call(stage, prompt, payload, contract, budget):
            nonlocal attempts
            attempts += 1
            timing = time.perf_counter()
            metric = diagnostics.setdefault(stage, {'calls': 0, 'errors': 0, 'ms': 0})
            metric['calls'] += 1
            try:
                payload = complete_json(self.model, prompt, payload, contract, budget)
                metric['status'] = 'ok'
                return payload
            except ModelError:
                metric['status'] = 'error'
                metric['errors'] += 1
                return None
            finally:
                metric['ms'] += round((time.perf_counter() - timing) * 1000)

        question = normalized_input(question).strip()
        if BLOCKED_REQUEST.search(question) or BYPASS_REQUEST.search(question):
            diagnostics['understanding'] = {'status': 'blocked'}
            yield finish(notice('refused', REFUSED))
            return
        if self.model is None:
            diagnostics['understanding'] = {'status': 'unavailable'}
            yield finish(notice('missing', NO_MODEL))
            return
        try:
            active = self.workspace.active(role, owner)
            attached = self.workspace.context(role, owner, None, selected) if selected else []
        except (OSError, RuntimeError, ValueError):
            diagnostics['search'] = {'status': 'error', 'errors': 1}
            yield finish(notice('missing', 'Сейчас не удалось открыть доступные источники. Попробуйте повторить запрос.'))
            return
        if set(selected) != {doc_key(r) for r in attached}:
            diagnostics['context'] = {'status': 'unavailable_attachment'}
            yield finish(notice('clarify', 'Один из документов недоступен. Проверьте вложения чата.'))
            return
        if self.model.config.provider != 'local':
            if any(row.get('private') or 'support' not in row['roles'] for row in attached):
                diagnostics['context'] = {'status': 'local_model_required'}
                yield finish(notice('refused', 'Для обсуждения этого документа требуется локальная модель.'))
                return
            active = [r for r in active if not r.get('private') and 'support' in r['roles']]
            history = ()
        allowed = {r['ref']: r for r in [*active, *attached]
                   if r['text'].strip() and not BLOCKED_EVIDENCE.search(normalized_input(r['title'] + '\n' + r['text']))}
        dialogue, focus = dialogue_context(history, allowed)
        diagnostics['context'] = {'status': 'ok', 'turns': len(dialogue), 'omitted': len(history) - len(dialogue),
                                  'attachments': len(selected)}
        attachment_titles = [r['title'] for r in document_rows(list(allowed.values())) if doc_key(r) in selected]
        assistant_reference = next((t['assistant'] for t in reversed(dialogue) if 'assistant' in t), '')
        users = [t['user'] for t in dialogue]

        knowledge = Knowledge(list(allowed.values()), selected, [r['ref'] for r in active])
        previous_sources = list(dict.fromkeys(allowed[ref]['title'] for ref in focus))
        if not focus and users:
            focus = knowledge.previous_matches(users[-1])
        lookup = {'kind': 'search', 'query': question[:500], 'scope': 'auto', 'mode': 'find'}

        def fetch(requests):
            timing = time.perf_counter()
            metric = diagnostics.setdefault('search', {'ms': 0, 'errors': 0})
            try:
                knowledge.fetch(requests, focus)
            except (OSError, RuntimeError, ImportError):
                metric.update(status='error', errors=metric['errors'] + 1)
                return False
            finally:
                metric['ms'] += round((time.perf_counter() - timing) * 1000)
            metric.update(status='ok' if knowledge.items else 'empty', lookups=len(knowledge.lookups),
                          passages=len(knowledge.items), conflicts=len(knowledge.conflicts))
            return True

        yield {'stage': STAGES['search']}
        if not fetch([lookup]):
            yield finish(notice('missing', 'Поиск по доступным материалам не завершился. Попробуйте повторить запрос.'))
            return

        context = {'dialogue': users, 'previous': assistant_reference,
                   'previous_sources': previous_sources, 'attachments': attachment_titles}

        def compose(can_search):
            materials = {'evidence': [knowledge.proof(i) for i in knowledge.items], 'can_search': can_search,
                         'unresolved': [[{'title': r['title'], 'text': next(passages(r['text']))}
                                         for r in rows] for rows in knowledge.conflicts.values()],
                         **context, 'current': question}
            return call('generation', WRITE, materials, ANSWER_SCHEMA, 1000)

        yield {'stage': STAGES['understand']}
        data = compose(True)
        if data is not None and data['action'] == 'search':
            requests = [tool for tool in data['tools'] if tool['kind'] == 'search' and
                        tool['query'].strip() and tool['query'].casefold().strip() != lookup['query'].casefold().strip()]
            if requests:
                yield {'stage': STAGES['search']}
                if not fetch(requests):
                    yield finish(notice('missing', 'Поиск по доступным материалам не завершился. Попробуйте повторить запрос.'))
                    return
            yield {'stage': STAGES['write']}
            data = compose(False)
        if data is None:
            yield finish(notice('missing', NO_MODEL))
            return

        action = intent = data['action']
        diagnostics['understanding'] = {'status': 'ok', 'action': action}
        if action in ('outside', 'social'):
            yield finish(notice('refused' if action == 'outside' else 'conversation',
                                OUTSIDE if action == 'outside' else SOCIAL))
            return
        if action == 'catalog':
            # The catalogue is an independent metadata lookup. Do not mix it with initial content hits.
            knowledge = Knowledge(list(allowed.values()), selected, [r['ref'] for r in active])
            tools = [t for t in data['tools'] if t['kind'] == 'catalog'] or [
                {'kind': 'catalog', 'query': '', 'scope': 'auto', 'mode': 'survey'}]
            if not fetch(tools):
                yield finish(notice('missing', 'Каталог сейчас недоступен. Попробуйте повторить запрос.'))
                return
            hits = list({row['ref']: (row, quote) for row, quote, _, _ in knowledge.items.values()}.values())
            if not hits:
                yield finish(notice('catalog', 'По этому запросу в доступном каталоге документы не найдены.'))
                return
            names = '\n'.join(f'- {row["title"]} · версия {row["version"]}' for row, _ in hits)
            yield finish(result('catalog', [{'text': '**Документы из вашей библиотеки**\n\n' + names,
                                             'refs': [row['ref'] for row, _ in hits]}], sources_for(hits)))
            return
        if action in ('missing', 'search', 'conflict'):
            yield finish(render([], knowledge, 'work', [], conflict=action == 'conflict'))
            return

        candidates = [{'id': i, 'text': block['text'].strip(),
                       'sources': [knowledge.proof(ref) for ref in block['refs']]}
                      for i, block in enumerate(data['blocks'], 1) if safe_text(block['text'], 650)
                      and len(set(block['refs'])) == len(block['refs'])
                      and all(ref in knowledge.items for ref in block['refs'])
                      and (action != 'clarify' or not block['refs'])]
        malformed = len(data['blocks']) - len(candidates)
        if not candidates:
            diagnostics['generation']['status'] = 'empty'
            yield finish(notice('clarify', CLARIFY) if action == 'clarify' else render([], knowledge, 'work', []))
            return
        yield {'stage': STAGES['verify']}
        audit = call('verification', CHECK, {'dialogue': users, 'previous_sources': previous_sources,
                     'paragraphs': candidates, 'current': question},
                     AUDIT_SCHEMA, 950)
        if audit is None:
            yield finish(notice('missing', NO_MODEL))
            return
        accepted, rejected = review_blocks(audit, candidates)
        accepted, invalid_proof = candidate_blocks({'blocks': accepted}, knowledge)
        reasons = Counter(rejected + invalid_proof + ['invalid_block'] * malformed)
        diagnostics['verification'].update(accepted=len(accepted), rejected=sum(reasons.values()),
                                           uncovered=len(audit['uncovered']), reasons=dict(reasons))
        if action == 'clarify' and not any(b['kind'] == 'question' for b in accepted):
            yield finish(notice('clarify', CLARIFY))
        else:
            delivery = None
            direct = audit['direct_quote']
            bound = {s['id']: s for item in candidates for s in item['sources']}
            source = bound.get(direct['id'])
            if (action == 'answer' and not accepted and source and source['kind'] == 'passage'
                    and source['current'] and safe_text(direct['text'], 240) and direct['text'] in source['text']):
                diagnostics['verification']['direct_quote'] = True
                accepted = [{'text': direct['text'], 'kind': 'requirement', 'sources': [source]}]
                delivery = 'verified_quote'
            yield finish(render(accepted, knowledge, 'work', audit['uncovered'] or (bool(reasons) and not delivery),
                                delivery=delivery))
