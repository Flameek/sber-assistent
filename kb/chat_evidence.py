"""Read-only retrieval and passage budgets for the dialogue pipeline."""
from collections import Counter
import re

from .dialogue import named_areas
from .grounding import content_terms
from .retrieval import retrieve
from .workspace import doc_key, portable_source, resolve_policy

PASSAGE_BREAK = re.compile(r'(?<=[.!?])\s+|\n+')
PASSAGE_LIMIT = 520
CATALOG_LIMIT = 14


def passages(text):
    """Keep offsets implicit by copying contiguous substrings of the source."""
    for piece in PASSAGE_BREAK.split(text):
        piece = piece.strip()
        if not piece:
            continue
        while len(piece) > PASSAGE_LIMIT:
            cut = piece.rfind(' ', 300, PASSAGE_LIMIT)
            cut = cut if cut > 0 else PASSAGE_LIMIT
            yield piece[:cut]
            piece = piece[cut:].lstrip()
        if piece:
            yield piece


def document_rows(rows):
    return list({doc_key(row): row for row in reversed(rows)}.values())


def catalog(rows, query=''):
    """The catalog contains authoritative metadata, never model-proposed titles."""
    docs = document_rows(rows)
    if not docs:
        return 'В вашем рабочем пространстве пока нет доступных документов.', []
    counts = Counter('Личные документы' if row.get('private') else row['area'] for row in docs)
    ranked = retrieve([{**r, 'text': r['area']} for r in docs], query, mode='bm25') if query else []
    if ranked:
        by_ref = {r['ref']: r for r in docs}
        choices = [by_ref[r['ref']] for r in ranked[:CATALOG_LIMIT]]
    else:
        grouped = {area: [r for r in docs if ('Личные документы' if r.get('private') else r['area']) == area]
                   for area in counts}
        choices = [group[i] for i in range(CATALOG_LIMIT) for group in grouped.values() if i < len(group)][:CATALOG_LIMIT]
    areas = ', '.join(f'{area} ({count})' for area, count in sorted(counts.items()))
    listing = '\n'.join(f'- {row["title"]} · версия {row["version"]}' for row in choices)
    tail = '\n\nПолный список доступен в разделе «Документы».' if len(choices) < len(docs) else ''
    return f'Доступно документов: **{len(docs)}**.\n\nРазделы: {areas}.\n\n{listing}{tail}', choices


def interleave(groups):
    return [items[i] for i in range(max(map(len, groups), default=0)) for items in groups if i < len(items)]


def candidate_rows(task, rows, selected, focused, correction):
    """Pool and policy are resolved separately for every requested operation."""
    selected = set(selected)
    attached = [r for r in rows if doc_key(r) in selected]
    public = [r for r in rows if not r.get('private')]
    query = task['question']
    areas = named_areas(query, public)
    if attached and (task['scope'] == 'attachments' or not areas):
        pool = attached
    else:
        pool = public if attached else rows
    if areas and pool is not attached:
        pool = [r for r in pool if r['area'].casefold() in areas]

    probes = [query, *task['queries']]
    ranked = [retrieve(pool, probe)[:5] for probe in dict.fromkeys(probes)]
    # For implicit references, inspected sections carry context across turns.
    focus_set = set(focused)
    focus_rows = [r for r in pool if r['ref'] in focus_set]
    anchor = focus_rows if (correction or task['followup']) and not areas else []
    alternatives = interleave(ranked)
    if anchor and task['goal'] not in ('compare', 'overview'):
        anchor_docs = {doc_key(r) for r in anchor}
        subject = content_terms(query)
        alternatives = [r for r in alternatives if r['ref'] in focus_set or doc_key(r) not in anchor_docs or
                        len(subject & content_terms(r['text'])) >= min(2, len(subject))]
    hits = list({r['ref']: r for r in [*anchor, *alternatives]}.values())
    if not hits and len(pool) <= 8:
        hits = pool
    if attached and pool is attached and task['goal'] in ('compare', 'overview'):
        hits = interleave([[r for r in hits if doc_key(r) == key] or
                            [r for r in pool if doc_key(r) == key]
                            for key in dict.fromkeys(doc_key(r) for r in attached)])
    chosen = hits[:7]
    comparing_versions = (task['goal'] == 'compare' and pool is attached and len(selected) > 1
                          and len({r['id'] for r in chosen}) == 1)
    if comparing_versions:
        return chosen, []
    permitted, conflicts = resolve_policy(pool, chosen)
    lead = chosen[0]['ref'] if chosen else None
    conflict = next((records for ref, _, records in conflicts if ref == lead), [])
    return permitted, conflict


def packet(tasks, rows, selected, focus, correction=False):
    """Fair round-robin budgeting. A long first source cannot consume all slots."""
    evidence = {}
    groups = []
    part_refs = {}
    conflicts = {}
    for part, task in enumerate(tasks, 1):
        chosen, conflict = candidate_rows(task, rows, selected, focus, correction)
        if conflict:
            conflicts[part] = conflict[:3]
        part_refs[part] = set()
        terms = content_terms(' '.join([task['question'], *task['queries']]))
        candidates = []
        for rank, row in enumerate(chosen):
            for offset, text in enumerate(passages(row['text'])):
                overlap = len(terms & content_terms(text))
                candidates.append((overlap * 2 - rank * .6, rank, offset, row, text))
        # Two sibling snippets in the top few sections often carry anaphora
        # and conditions. Reserve a slot per leading section before filling.
        ranked = sorted(candidates, key=lambda p: (-p[0], p[1], p[2]))
        leaders = {}
        for item in ranked:
            leaders.setdefault(item[1], item)
        proposed = list(leaders.values())[:3] + ranked
        unique = {(p[3]['ref'], p[2]): p for p in proposed}
        groups.append([(part, row, text) for _, _, _, row, text in list(unique.values())[:15]])
    seen = {}
    size = 0
    for part, row, text in interleave(groups):
        key = (row['ref'], text)
        number = seen.get(key)
        if number is None:
            size += len(text) + len(row['title']) + 32
            if len(evidence) >= 38 or size > 6000:
                break
            number = len(evidence) + 1
            evidence[number] = row, text
            seen[key] = number
        part_refs[part].add(number)
    return evidence, part_refs, conflicts


def sources_for(records):
    quotes = {}
    for row, text in records:
        quotes.setdefault(row['ref'], (row, []))[1].append(text)
    return [portable_source(row, '\n'.join(dict.fromkeys(parts))) for row, parts in quotes.values()]
