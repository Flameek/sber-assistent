"""Use conversation state as a reference to currently authorized evidence."""
import re

from .grounding import DEICTIC, REFERENCE, content_terms, section_hits
from .retrieval import tokens

SALUTATION = re.compile(
    r'^(?:(?:привет(?:ствую)?|здравствуй(?:те)?|здаров\w*|салют|hi|hello|hey|спасибо|благодарю)\b'
    r'|добр\w*\s+(?:день|вечер|утро)\b)[\s,!?.…:—-]*', re.I)
THANKS = re.compile(r'^(?:большое\s+)?(?:спасибо|благодарю)\b', re.I)
FAREWELL = re.compile(r'^(?:до свидания|до встречи|пока|увидимся)$', re.I)
CAPABILITY = re.compile(
    r'(?:что\s+(?:ты|вы)\s+(?:умеешь|умеете|можешь|можете)(?:\s+делать)?'
    r'|(?:в ч[её]м|чем|как)\s+(?:(?:ты|вы)\s+)?(?:можешь|можете)\s+(?:мне\s+)?помочь'
    r'|(?:расскажи(?:те)?\s+)?(?:о\s+)?(?:своих|твоих|ваших)\s+возможностях'
    r'|какие\s+у\s+(?:тебя|вас)\s+возможности'
    r'|что\s+(?:у\s+тебя\s+|у\s+вас\s+)?можно\s+спросить(?:\s+у\s+(?:тебя|вас))?'
    r'|что\s+я\s+могу\s+(?:у\s+(?:тебя|вас)\s+)?спросить'
    r'|кто\s+(?:ты|вы))', re.I)
ACKNOWLEDGMENT = re.compile(r'^(?:понял(?:а)?|ясно|хорошо|отлично)\b[\s,!?.…:—-]*', re.I)
POLITENESS = re.compile(r'\b(?:пожалуйста|подскажи(?:те)?|скажи(?:те)?)\b[, ]*', re.I)


def conversational_intent(question):
    """Recognize standalone conversation acts and preserve mixed work requests."""
    body = question.strip()
    acknowledgment = ACKNOWLEDGMENT.match(body)
    if acknowledgment:
        body = body[acknowledgment.end():]
    thanks = bool(THANKS.match(body))
    prefix = SALUTATION.match(body) or THANKS.match(body)
    if prefix:
        body = body[prefix.end():].lstrip(' ,!?.…:—-')
    simple = ' '.join(POLITENESS.sub(' ', body).strip(' ,!?.…:—-').split())
    if (not simple and prefix) or thanks and re.fullmatch(r'(?:большое|за\s+(?:помощь|ответ|подсказку))', simple, re.I):
        return ('thanks' if thanks else 'greeting'), question
    if not simple and acknowledgment:
        return 'acknowledge', question
    if re.fullmatch(r'как (?:у (?:тебя|вас) )?дела', simple, re.I):
        return 'greeting', question
    if FAREWELL.fullmatch(simple):
        return 'farewell', question
    if CAPABILITY.fullmatch(simple):
        return 'capabilities', question
    if not simple or re.fullmatch(r'(?:мне нужна помощь|помоги(?:те)?(?: мне)?|у меня вопрос|есть вопрос|нужна подсказка)', simple, re.I):
        return 'clarify', question
    return 'knowledge', body


def named_areas(question, rows):
    words = set(re.findall(r'[a-zа-яё][a-zа-яё0-9_-]*', question.casefold()))
    return (words | set(tokens(question))) & {row['area'].casefold() for row in rows}


def resolve_dialogue(question, history, available, selected):
    by_ref = {r['ref']: r for r in available}
    compatible = []
    anchor = None
    focus = []
    for turn in reversed(history[-40:]):
        result = turn.get('result', {})
        # Turns predating an explicit selection stay readable, but carry no focus across it.
        turn_scope = turn.get('selected')
        if turn_scope is not None and set(turn_scope) != set(selected):
            break
        refs = [s['ref'] for s in result.get('sources', ()) if s['ref'] in by_ref]
        if result.get('sources') and not refs or result.get('kind') == 'missing':
            break
        if not refs and result.get('kind') != 'clarify':
            continue
        compatible.append({'question': turn['question'][:350], 'status': result.get('kind'), 'refs': refs[:8]})
        if not refs:
            continue
        if not focus:
            focus = list(dict.fromkeys(refs))[:8]
        if set(r.split('#')[0] for r in focus) & set(r.split('#')[0] for r in refs) and not DEICTIC.search(turn['question']):
            anchor = turn['question'][:350]
            break
    terms = content_terms(question)
    # A conjunction alone ("а как ...") may introduce a new procedure.
    explicit_reference = DEICTIC.search(re.sub(r'^\s*(?:а|и|тогда)\s+', '', question, flags=re.I))
    references = bool(explicit_reference or REFERENCE.search(question) or
                      DEICTIC.search(question) and len(terms) <= 2)
    previous_question = compatible[0]['question'] if compatible and compatible[0]['status'] == 'clarify' else None
    clarification_reply = bool(previous_question and len(terms) <= 3)
    if named_areas(question, available) and not (explicit_reference or REFERENCE.search(question) or clarification_reply):
        return question, (), []
    if not references and not clarification_reply:
        return question, (), []
    if clarification_reply and terms:
        anchor = previous_question
    current = [by_ref[ref] for ref in focus]
    if REFERENCE.search(question):
        scope = available if selected else [r for r in available if r['ref'].split('#')[0] in {f.split('#')[0] for f in focus}]
        exact = section_hits(question, scope)
        if exact:
            current = exact
    query = '\n'.join(filter(None, (question, anchor)))
    history_excerpt = compatible[:5]
    if anchor and all(turn['question'] != anchor for turn in history_excerpt):
        record = next((turn for turn in compatible if turn['question'] == anchor), None)
        if record:
            history_excerpt.append(record)
    return query, tuple(r['ref'] for r in current), list(reversed(history_excerpt))
