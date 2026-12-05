"""Decide whether retrieved text covers a request, independently of its rank."""
from collections import Counter
from functools import lru_cache
import math
import re

from .retrieval import tokens
from .service import morph

# Discourse words say little about the requested subject. They remain in the prompt.
DISCOURSE = set('а я ты вы мы он она они оно это этот тот весь ещё уже только сам же там тут такой тогда свой такой ли бы просто очень вообще ну вот пожалуйста да нет спасибо привет здравствуйте добрый день вечер утро здорова подсказывать сказать рассказать объяснить показать мочь можно нужно надо хотеть что кто когда где куда сколько почему какой который как или либо если потом также быть сделать делаться происходить взять делать писать сообщать сработать находиться насколько нужный учебный рабочий новый найти'.split())
SOCIAL = {'INTJ', 'PRCL', 'NPRO', 'CONJ', 'PREP'}
REFERENCE = re.compile(r'\b(?:пункт(?:а|е|у|ом)?|раздел(?:а|е|у|ом)?|страниц\w*|стр)\.?\s*(\d{1,3}(?:\.\d{1,3})*)\b', re.I)
DEICTIC = re.compile(r'^\s*(?:а|и|тогда)\s|\b(?:там|этот|этом|этого|того|его|него|её|нее|предыдущ\w*|выше|ниже|перв\w*|втор\w*)\b', re.I)
CODE = re.compile(r'(?<!\w)(?:[A-Za-z]{2,}(?:-[A-Za-z0-9]{2,})+|[A-Za-z]{2,}\d{2,})(?!\w)')
GREETING = re.compile(r'\b(?:привет|приветствую|здравствуй(?:те)?|здаров\w*|здоров[ао]|салют|hi|hello|hey|спасибо|благодарю)\b|\bдобр\w*\s+(?:день|вечер|утро)\b', re.I)
SOURCE_QUESTION = re.compile(r'\b(?:документ\w*|регламент\w*|памятк\w*|инструкци\w*|раздел\w*|вводн\w*|текст\w*)\b', re.I)
READING_ACTION = re.compile(r'\b(?:процитир\w*|цитат\w*|дословн\w*|перескаж\w*|резюме|обзор|сравн\w*|целиком)\b', re.I)


QUANTITY = re.compile(r'\b(?:сколько|чему\s+рав[а-яё]+|каков[ао]?|какой|какая)\b', re.I)
MEASURE = {
    'mass': (r'килограмм\w*|грамм\w*|масса|вес', r'килограмм\w*|грамм\w*|kg|lbs?|pounds?|grams?|kilograms?'),
    'distance': (r'километр\w*|сантиметр\w*|миллиметр\w*|длина|расстояние',
                 r'километр\w*|сантиметр\w*|миллиметр\w*|km|cm|mm|met(?:er|re)s?|miles?'),
    'temperature': (r'градус\w*|температур\w*', r'градус\w*|цельси\w*|degrees?|fahrenheit|celsius|°[cfс]'),
}


def unsupported_quantity(question, rows):
    if not QUANTITY.search(question):
        return False
    requested = [units for description, units in MEASURE.values() if re.search(r'\b(?:' + description + r')\b', question, re.I)]
    return bool(requested) and all(not any(re.search(r'(?<![A-Za-zА-Яа-я])(?:' + units + r')(?![A-Za-zА-Яа-я])', r['text'], re.I)
                                           for r in rows) for units in requested)


@lru_cache(maxsize=24000)
def pos(term):
    return morph().parse(term)[0].tag.POS if term.isalpha() and not term.isascii() else None


def content_terms(text):
    return set(t for t in tokens(text) if t not in DISCOURSE and (t.isdecimal() or pos(t) not in SOCIAL))


def smalltalk(question):
    greeting = GREETING.search(question)
    if not greeting or content_terms(GREETING.sub(' ', question)) - {'дело', 'вопрос', 'порядок'}:
        return None
    return 'thanks' if re.search(r'спасибо|благодар', greeting[0], re.I) else 'greeting'


def section_hits(question, rows):
    match = REFERENCE.search(question)
    if not match:
        return []
    number = match[1]
    if re.match(r'стр', match[0], re.I):
        return [r for r in rows if str(r.get('page')) == number]
    return [r for r in rows if re.match(rf'^\s*§?\s*{re.escape(number)}(?:[.)\s]|$)', r.get('heading', ''))
            or number.isdecimal() and re.fullmatch(rf'(?:section|part)-0*{int(number)}', r['key'])]


def typo_match(a, b):
    if a == b:
        return 1.0
    if min(len(a), len(b)) < 5 or abs(len(a)-len(b)) > 1 or not a.isalpha() or not b.isalpha():
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    if len(a) < len(b):
        return 0.80 if a[diff:] == b[diff+1:] else 0.0
    return 0.80 if a[diff+1:] == b[diff+1:] or (a[diff:diff+2] == b[diff:diff+2][::-1] and a[diff+2:] == b[diff+2:]) else 0.0


@lru_cache(maxsize=32000)
def related(a, b):
    value = typo_match(a, b)
    if value or min(len(a), len(b)) < 6 or a.isascii() or b.isascii():
        return value
    # Russian inflections are lemmatized first. This also covers derivation, e.g.
    # «проверять» / «проверка», while preserving a weaker signal than exact matches.
    prefix = 0
    for left, right in zip(a.replace('ё', 'е'), b.replace('ё', 'е')):
        if left != right:
            break
        prefix += 1
    return 0.68 if prefix >= 6 and prefix >= min(len(a), len(b)) * 0.72 else 0.0


def operative_terms(question, requested):
    # An explicit procedure asks how or whether to perform an action. A shared noun
    # alone cannot support an unrelated action on the same system.
    if not re.search(r'\b(?:как|можно ли|разрешено ли|разрешается ли)\b', question, re.I):
        return set()
    return {t for t in requested if pos(t) in ('VERB', 'INFN')}


@lru_cache(maxsize=3000)
def source_terms(title, heading, body):
    return content_terms(title + ' ' + heading + ' ' + body)


@lru_cache(maxsize=12)
def frequencies(corpus):
    return Counter(term for fields in corpus for term in source_terms(*fields))


def document_support(question, candidates, corpus, focused=(), *, broad=False):
    """Return supported refs. Coverage of the request and lexical recall are different quantities."""
    focus = set(focused)
    if broad or section_hits(question, candidates):
        matched = section_hits(question, candidates)
        return {r['ref'] for r in matched or candidates}
    requested = content_terms(question)
    if not requested:
        return set(focus)
    operations = operative_terms(question, requested)
    required_codes = {m.lower() for m in CODE.findall(question)}
    # Uploaded documents need no authored intent labels. Fit only to visible text.
    count = len(corpus)
    term_count = frequencies(tuple((r['title'], r.get('heading', ''), r['text']) for r in corpus))
    weights = {t: 1 + math.log((1 + count)/(1 + term_count[t])) for t in requested}
    # Missing proper names, numbers and codes matter; frequent verbs are weaker anchors.
    for term in requested:
        if pos(term) in ('VERB', 'INFN'):
            weights[term] *= 0.72
        elif term.isdecimal():
            weights[term] *= 0.55
    supported = set()
    for r in candidates:
        text = ' '.join((r['title'], r.get('heading', ''), r['text']))
        if required_codes - {m.lower() for m in CODE.findall(text)}:
            continue
        terms = source_terms(r['title'], r.get('heading', ''), r['text'])
        matched = {t: (1.0 if t in terms else max((related(t, w) for w in terms), default=0.0)) for t in requested}
        coverage = sum(weights[t]*value for t, value in matched.items()) / sum(weights.values())
        hits = sum(value > 0 for value in matched.values())
        anchors = sum(value > 0 and not t.isdecimal() and pos(t) not in ('VERB', 'INFN', 'ADVB') for t, value in matched.items())
        uncovered_operation = operations and not any(matched[t] for t in operations)
        noun_coverage = sum(matched[t] > 0 for t in requested if pos(t) == 'NOUN')
        if uncovered_operation and not focus and not required_codes and len(requested) <= 4 and noun_coverage >= 2:
            continue
        if required_codes and hits >= 2 and coverage >= 0.38:
            supported.add(r['ref'])
        elif anchors and hits >= min(2, len(requested)) and coverage >= 0.47:
            supported.add(r['ref'])
        elif r['ref'] in focus and hits >= 1 and coverage >= 0.43:
            supported.add(r['ref'])
    return supported
