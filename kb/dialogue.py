"""Use conversation state as a reference to currently authorized evidence."""
from .grounding import DEICTIC, REFERENCE, content_terms, section_hits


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
            if compatible:
                break
            continue
        refs = [s['ref'] for s in result.get('sources', ()) if s['ref'] in by_ref]
        if not refs and result.get('kind') not in ('clarify', 'missing', 'answer'):
            continue
        if result.get('sources') and not refs:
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
    references = bool(DEICTIC.search(question) or REFERENCE.search(question))
    previous_question = compatible[0]['question'] if compatible and compatible[0]['status'] == 'clarify' else None
    if not references and not (previous_question and len(terms) <= 3):
        return question, (), []
    if previous_question and terms:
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
