"""Read-only search and catalogue tools over a server-authorized snapshot."""
from collections import Counter
import re

from .grounding import content_terms
from .retrieval import retrieve
from .workspace import doc_key, portable_source, resolve_policy

PARAGRAPHS = re.compile(r'\n\s*\n')
PASSAGE_LIMIT = 700


def passages(text):
    """Keep conditions adjacent and preserve contiguous quotes."""
    for piece in PARAGRAPHS.split(text):
        piece = piece.strip()
        while len(piece) > PASSAGE_LIMIT:
            cut = max(piece.rfind('\n', 420, PASSAGE_LIMIT), piece.rfind('. ', 420, PASSAGE_LIMIT) + 1)
            if cut < 420:
                cut = piece.rfind(' ', 420, PASSAGE_LIMIT)
            cut = cut if cut >= 420 else PASSAGE_LIMIT
            yield piece[:cut]
            piece = piece[cut:].lstrip()
        if piece:
            yield piece


def document_rows(rows):
    return list({doc_key(row): row for row in reversed(rows)}.values())


def interleave(groups):
    return [items[i] for i in range(max(map(len, groups), default=0)) for items in groups if i < len(items)]


def by_document(rows):
    groups = {}
    for row in rows:
        groups.setdefault(doc_key(row), []).append(row)
    return interleave(list(groups.values()))


class Knowledge:
    def __init__(self, rows, selected, active):
        self.rows = rows
        self.selected = set(selected)
        self.active = set(active)
        self.items = {}
        self.ids = {}
        self.lookups = []
        self.conflicts = {}
        self.chars = 0

    def pool(self, scope):
        if scope == 'attached' or self.selected and scope == 'auto':
            return [r for r in self.rows if doc_key(r) in self.selected]
        if scope == 'library':
            return [r for r in self.rows if not r.get('private') and r['ref'] in self.active]
        return self.rows

    def catalog(self, pool, query):
        docs = document_rows(pool)
        counts = Counter(r['area'] if not r.get('private') else 'Личные документы' for r in docs)
        if query:
            lookup = [{**r, 'text': r['area'], 'original': r} for r in docs]
            docs = [r['original'] for r in retrieve(lookup, query, mode='bm25')]
        else:
            groups = [[r for r in docs if (r['area'] if not r.get('private') else 'Личные документы') == area]
                      for area in counts]
            docs = interleave(groups)
        return [(r, next(passages(r['text'])), 'catalog', 'Название: ' + r['title'])
                for r in docs[:10]], [], len(docs)

    def search(self, pool, query, survey, focus):
        attachments = [r for r in pool if doc_key(r) in self.selected]
        known = [r for r in pool if r['ref'] in focus][:2]
        ranked = retrieve(pool, query)[:5] if query else []
        if known and not survey:
            keys = {doc_key(r) for r in known}
            siblings = [r for r in pool if doc_key(r) in keys and r not in known]
            adjacent = retrieve(siblings, query) if query else []
            adjacent = list({r['ref']: r for r in adjacent + siblings}.values())
            ranked = ranked[:2] + known + adjacent[:2] + ranked[2:]
        if survey:
            ranked = by_document(list({r['ref']: r for r in ranked + attachments}.values()))
        elif len(attachments) <= 6:
            ranked += attachments
        ranked = list({r['ref']: r for r in ranked}.values())[:8]

        # A selected historic version can be read as a document. Keep it
        # out of current-policy resolution and mark its status for synthesis.
        archived = [r for r in ranked if r['ref'] not in self.active]
        current = [r for r in ranked if r['ref'] in self.active]
        policy_pool = [r for r in self.rows if r['ref'] in self.active and not r.get('private')]
        policy_pool += [r for r in pool if r.get('private')]
        permitted, rejected = resolve_policy(policy_pool, current)
        conflicts = next((peers for ref, _, peers in rejected if current and ref == current[0]['ref']), [])
        allowed_refs = {r['ref'] for r in permitted + archived}
        ranked = [r for r in ranked if r['ref'] in allowed_refs]
        ranked += [r for r in permitted if r['ref'] not in {row['ref'] for row in ranked}]
        terms = content_terms(query)
        chunks = [sorted(passages(r['text']), key=lambda p: -len(terms & content_terms(p))) for r in ranked]
        items = [[(r, p, 'passage', p) for p in group] for r, group in zip(ranked, chunks)]
        return interleave(items)[:7], conflicts, len(ranked)

    def previous_matches(self, question):
        # An unanswered previous turn still supplies topic terms from this chat.
        return [r['ref'] for r in retrieve(self.pool('auto'), question, mode='bm25')[:2]]

    def fetch(self, tools, focus=()):
        batches = []
        for tool in tools:
            pool = self.pool(tool['scope'])
            if tool['kind'] == 'catalog':
                items, conflicts, count = self.catalog(pool, tool['query'])
            else:
                items, conflicts, count = self.search(pool, tool['query'], tool['mode'] == 'survey', focus)
            lookup = {**tool, 'matched': count, 'evidence': [], 'conflict': bool(conflicts)}
            batches.append([(lookup, item) for item in items])
            self.lookups.append(lookup)
            if conflicts:
                self.conflicts[len(self.lookups)] = conflicts[:3]
        for lookup, (row, quote, kind, text) in interleave(batches):
            key = row['ref'], quote, kind
            number = self.ids.get(key)
            if number is None:
                size = len(text) + len(row['title']) + len(row.get('heading', '')) + 65
                if len(self.items) >= 30 or self.chars + size > 6700:
                    continue
                number = len(self.items) + 1
                self.chars += size
                self.ids[key] = number
                self.items[number] = row, quote, kind, text
            lookup['evidence'].append(number)

    def proof(self, number):
        row, _, kind, text = self.items[number]
        return {'id': number, 'kind': kind, 'title': row['title'], 'version': row['version'],
                'heading': row.get('heading', ''), 'current': row['ref'] in self.active, 'text': text}


def sources_for(records):
    quotes = {}
    for row, text in records:
        quotes.setdefault(row['ref'], (row, []))[1].append(text)
    return [portable_source(row, '\n'.join(dict.fromkeys(parts))) for row, parts in quotes.values()]
