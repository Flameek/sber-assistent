"""Authorized tools and publication for model-directed security dialogues."""
from collections import Counter
from functools import lru_cache
import re
import time

from .chat_evidence import Knowledge, document_rows, passages, sources_for
from .chat_protocol import ANSWER_SCHEMA, AUDIT_SCHEMA, CHECK, PLAN, PLAN_SCHEMA, WRITE, complete_json
from .llm import ModelError
from .service import morph
from .workspace import BLOCKED_EVIDENCE, BLOCKED_REQUEST, BYPASS_REQUEST, REFUSED, doc_key, normalized_input

NO_MODEL = 'Сейчас не удалось подготовить проверенный ответ. Попробуйте повторить запрос.'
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
        if len(recent) <= 3 and turn['result']['kind'] in ('answer', 'partial'):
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
    verified = {v['id']: v for v in data['verdicts'] if counts[v['id']] == 1
                and v['support'] and v['relevant'] and v['reason'] == 'ok' and v['basis'].strip()}
    accepted = [{'text': item['text'], 'kind': verified[item['id']]['kind'], 'refs': verified[item['id']]['refs']}
                for item in candidates if item['id'] in verified]
    reasons = {v['id']: v['reason'] if v['reason'] != 'ok' else 'unsupported' if not v['support'] else 'irrelevant'
               for v in data['verdicts'] if counts[v['id']] == 1}
    rejected = [{'text': item['text'], 'reason': reasons.get(item['id'], 'missing_verdict')}
                for item in candidates if item['id'] not in verified]
    return accepted, rejected


def render(blocks, knowledge, intent, uncovered):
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
    for rows in knowledge.conflicts.values():
        records = [(row, next(passages(row['text']))) for row in rows]
        refs = list(dict.fromkeys(row['ref'] for row in rows))
        if any(b['refs'] == refs for b in public):
            continue
        source_records.extend(records)
        public.append({'text': 'По одной из частей найдены равноприоритетные версии процедуры. Требуется уточнить, какая применима.',
                       'kind': 'conflict', 'refs': refs})
    kinds = {b['kind'] for b in public}
    if not public:
        return notice('missing', NO_MODEL)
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
    return result(kind, public, sources_for(source_records), delivery='model' if blocks else kind)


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

        yield {'stage': STAGES['understand']}
        plan = call('understanding', PLAN, {'dialogue': users, 'assistant_reference': assistant_reference,
                    'attachments': attachment_titles, 'current': question}, PLAN_SCHEMA, 680)
        if plan is None:
            yield finish(notice('missing', NO_MODEL))
            return
        intent = plan['intent']
        knowledge = Knowledge(list(allowed.values()), selected, [r['ref'] for r in active])
        tools = plan['tools']
        if intent == 'work' and not tools:
            tools = [{'kind': 'search', 'query': plan['objective'][:240], 'scope': 'auto', 'mode': 'find'}]
        context = {'dialogue': users,
                   'assistant_reference': assistant_reference if plan['refer'] else '',
                   'intent': intent, 'attachments': attachment_titles}
        focus = focus if plan['related'] else []
        diagnostics['understanding']['tools'] = len(tools)

        def contextual_tools(requests):
            if not selected or plan['include_library']:
                return requests
            return [{**tool, 'scope': 'attached'} if tool['kind'] == 'search' else tool for tool in requests]

        def fetch(requests):
            timing = time.perf_counter()
            try:
                knowledge.fetch(contextual_tools(requests), focus)
            except (OSError, RuntimeError, ImportError):
                previous = diagnostics.get('search', {})
                diagnostics['search'] = {**previous, 'status': 'error', 'errors': previous.get('errors', 0) + 1,
                                         'ms': previous.get('ms', 0) + round((time.perf_counter() - timing) * 1000)}
                return False
            diagnostics['search'] = {'status': 'ok' if knowledge.items else 'empty' if requests else 'skipped',
                                     'ms': round((time.perf_counter() - timing) * 1000)
                                     + diagnostics.get('search', {}).get('ms', 0),
                                     'lookups': len(knowledge.lookups), 'passages': len(knowledge.items),
                                     'conflicts': len(knowledge.conflicts)}
            return True

        if tools:
            yield {'stage': STAGES['search']}
        if not fetch(tools):
            yield finish(notice('missing', 'Поиск по доступным материалам не завершился. Попробуйте повторить запрос.'))
            return
        if tools and all(t['kind'] == 'catalog' for t in tools):
            hits = list({row['ref']: (row, quote) for row, quote, _, _ in knowledge.items.values()}.values())
            if not hits:
                yield finish(notice('catalog', 'По этому запросу в доступном каталоге документы не найдены.'))
                return
            names = '\n'.join(f'- {row["title"]} · версия {row["version"]}' for row, _ in hits)
            yield finish(result('catalog', [{'text': '**Документы из вашей библиотеки**\n\n' + names,
                                             'refs': [row['ref'] for row, _ in hits]}], sources_for(hits)))
            return
        best, uncovered, feedback = [], [], {}
        for attempt in range(2):
            yield {'stage': STAGES['write']}
            data = call('generation', WRITE, {**context, 'lookups': knowledge.lookups,
                        'evidence': [knowledge.proof(i) for i in knowledge.items], 'review': feedback,
                        'current': question}, ANSWER_SCHEMA, 1000)
            if data is None:
                feedback = {'format': 'Нужен корректный структурированный ответ.'}
                continue
            candidates = [{'id': i, 'text': text.strip()} for i, text in enumerate(data['paragraphs'], 1)
                          if safe_text(text, 800)]
            invalid = ['invalid_block'] * (len(data['paragraphs']) - len(candidates))
            if invalid:
                metric = diagnostics['generation']
                metric['invalid_blocks'] = metric.get('invalid_blocks', 0) + len(invalid)
            if not candidates:
                diagnostics['generation']['status'] = 'empty'
                feedback = {'rejected': invalid or ['Пустой ответ']}
                continue
            yield {'stage': STAGES['verify']}
            audit = call('verification', CHECK, {'dialogue': users, 'paragraphs': candidates,
                         'evidence': [knowledge.proof(i) for i in knowledge.items], 'current': question},
                         AUDIT_SCHEMA, 950)
            if audit is None:
                feedback = {'format': 'Черновик не удалось проверить.'}
                continue
            accepted, rejected = review_blocks(audit, candidates)
            accepted, invalid_proof = candidate_blocks({'blocks': accepted}, knowledge)
            invalid.extend(invalid_proof)
            gaps = audit['uncovered']
            diagnostics['verification'].update(accepted=len(accepted), rejected=len(rejected) + len(invalid_proof),
                                               uncovered=len(gaps), reasons=dict(Counter(
                                                   [item['reason'] for item in rejected] + invalid_proof)))
            if not rejected and not invalid and not gaps:
                best, uncovered = accepted, []
                break
            def quality(blocks, gaps):
                return (sum(b['kind'] in ('requirement', 'inference') for b in blocks),
                        -len(gaps), bool(blocks))
            if quality(accepted, gaps) > quality(best, uncovered) or not best:
                best, uncovered = accepted, gaps
            feedback = {'rejected': invalid + rejected, 'uncovered': gaps}
            extra = [t for t in contextual_tools(audit['searches']) if all(
                (t['kind'], t['scope'], t['query'].casefold()) != (s['kind'], s['scope'], s['query'].casefold())
                for s in knowledge.lookups)]
            if attempt == 0 and intent == 'work' and extra:
                yield {'stage': STAGES['search']}
                if not fetch(extra):
                    break
            elif not rejected and not invalid and any(b['kind'] in ('gap', 'question') for b in accepted):
                break

        yield finish(render(best, knowledge, intent, uncovered))
