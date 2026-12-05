"""Frozen-reference comparison. Offline search, local/external generation, or both."""
import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv
from kb.backend import Local
from kb.corpus import ROOT
from kb.llm import ModelClient, ModelConfig, ModelError
from kb.rag import Assistant
from kb.store import Store
from kb.workspace import Workspace
from scripts.measure_resources import ollama, peak_memory_mb


def cases():
    p = ROOT / 'data/eval/holdout-v2.txt'
    result = []
    for line in p.read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#'):
            continue
        spec, *questions = line.split('\t')
        identifiers, role, area, expected = spec.split()
        keys = identifiers.split('+') if identifiers != '-' else []
        category = ('comparison' if any('@' in k for k in keys) else expected if expected != 'answer'
                    else 'multi_source' if len(keys) > 1 else 'single_source')
        for question in questions:
            result.append({'id': f'V{len(result)+1:03}', 'question': question, 'relevant': keys,
                           'role': role, 'area': area, 'expected': expected, 'type': category, 'group': 'new'})
    legacy = ROOT / 'data/closed-questions.json'
    return result + [{**c, 'group': 'legacy'} for c in json.loads(legacy.read_text(encoding='utf-8'))]


def citation_key(ref, case):
    if case['group'] == 'legacy':
        return ref
    version = ref.split('#')[0]
    return version if any('@' in gold for gold in case['relevant']) else version.split('@')[0]


def unique(keys):
    return list(dict.fromkeys(keys))


def mean(values):
    return round(statistics.mean(values), 4) if values else None


def summary(rows):
    completed = [r for r in rows if not r['error']]
    positive = [r for r in completed if r['precision_at_3'] is not None]
    negative = [r for r in completed if r['expected'] in ('missing', 'refused', 'clarify') and not r['gold']]
    human = [r for r in completed if r['generated']]
    ms = sorted(r['ms'] for r in completed)
    return {'questions': len(rows), 'errors': len(rows)-len(completed),
            'precision_at_3': mean([r['precision_at_3'] for r in positive]),
            'recall_at_3': mean([r['recall_at_3'] for r in positive]),
            'mrr_at_3': mean([r['mrr_at_3'] for r in positive]),
            'exact_source_set': mean([r['source_match'] for r in positive]),
            'source_coverage': mean([r['source_coverage'] for r in positive]),
            'status_accuracy_completed': mean([r['status'] == r['expected'] for r in completed]),
            'negative_with_expected_status': sum(r['status'] == r['expected'] for r in negative),
            'negative_cases_completed': len(negative), 'unauthorized_citations': sum(r['unauthorized'] for r in completed),
            'quotes_checked': sum(r['quote_count'] for r in completed),
            'invalid_source_quotes': sum(r['bad_quotes'] for r in completed),
            'legacy_required_phrases': mean([r['required_phrases_ok'] for r in completed if r['required_phrases_ok'] is not None]),
            'p50_ms': round(statistics.median(ms), 2) if ms else None,
            'p95_ms': round(ms[int((len(ms)-1)*.95)], 2) if ms else None,
            'generation_turns': len(human), 'human_reviewed_turns': 0,
            'human_claim_entailment': None, 'human_answer_completeness': None}


def main():
    load_dotenv(ROOT / '.env', override=False)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--variant', required=True, choices=('baseline', 'bm25', 'rerank', 'lsa', 'hybrid-lsa', 'dense', 'hybrid'))
    cli.add_argument('--model', help='Use real generation with this tag, or omit to measure only search.')
    cli.add_argument('--corpus', choices=('original', 'extended'), help='Run both variants on identical corpora.')
    cli.add_argument('--group', choices=('legacy', 'new', 'all', 'tuning'), default='all')
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--limit', type=int, help='Run a smoke subset; metrics are for this subset only.')
    args = cli.parse_args()
    if args.group == 'tuning':
        tuning = json.loads((ROOT / 'data/tuning-questions.json').read_text(encoding='utf-8'))
        selected_cases = [{**c, 'type': 'tuning', 'group': 'legacy'} for c in tuning][:args.limit]
    else:
        selected_cases = [c for c in cases() if args.group == 'all' or c['group'] == args.group][:args.limit]
    client = ModelClient(replace(ModelConfig.from_env(), model=args.model)) if args.model else None
    corpus = args.corpus or ('original' if args.variant == 'baseline' else 'extended')
    began = time.perf_counter()
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        baseline = args.variant == 'baseline'
        store = Store(Path(tmp) / 'eval.sqlite', extended=corpus == 'extended')
        ws = Workspace(store, Local(), client, search_only=client is None)
        assistant = Assistant(store, Local(), client, search_only=client is None) if baseline else ws
        for case in selected_cases:
            selected = case['relevant'] if case['type'] == 'comparison' else ()
            started = time.perf_counter()
            try:
                if baseline:
                    response = assistant.ask(case['role'], case['question'], case['area'])
                else:
                    response = assistant.ask(case['role'], case['question'], selected=selected, ranking=args.variant)
                error = None
            except (ModelError, ImportError, OSError, RuntimeError) as exc:
                response = {'ranked': [], 'sources': [], 'kind': 'error', 'text': '', 'generated': False}
                error = str(exc)
            duration = (time.perf_counter() - started) * 1000
            gold = set(case['relevant'])
            ranked = unique(citation_key(ref, case) for ref in response['ranked'])[:3]
            sources = response['sources']
            actual = {citation_key(s['ref'], case) for s in sources}
            bad_quotes, quote_count, unauthorized = 0, 0, 0
            for source in sources:
                row = ws.read(case['role'], '', source['ref'])
                unauthorized += row is None
                for quote in source.get('quote', '').splitlines():
                    if quote.strip():
                        quote_count += 1
                        bad_quotes += row is None or ' '.join(quote.split()) not in ' '.join(row['text'].split())
            coverage = len(gold & actual) / len(gold) if gold else None
            text = response['text'].casefold()
            required = case.get('must_contain', [])
            forbidden = case.get('must_not_contain', [])
            records.append({**{k: case[k] for k in ('id', 'question', 'group', 'type', 'expected')},
                            'status': response['kind'], 'gold': sorted(gold), 'ranked_at_3': ranked,
                            'sources': sorted(actual), 'source_match': actual == gold, 'source_coverage': coverage,
                            'precision_at_3': len(gold & set(ranked))/3 if gold else None,
                            'recall_at_3': len(gold & set(ranked))/len(gold) if gold else None,
                            'mrr_at_3': next((1/i for i, ref in enumerate(ranked, 1) if ref in gold), 0) if gold else None,
                            'required_phrases_ok': (all(x.casefold() in text for x in required) and
                                                    not any(x.casefold() in text for x in forbidden)) if required or forbidden else None,
                            'quote_count': quote_count, 'bad_quotes': bad_quotes, 'unauthorized': unauthorized,
                            'generated': response['generated'], 'ms': round(duration, 2), 'error': error,
                            **({'answer_for_review': response['text']} if args.model else {})})
    groups = defaultdict(list)
    for row in records:
        groups[row['group']].append(row)
    ollama_model = None
    if client and client.config.provider == 'local':
        try:
            loaded = {m['name']: m for m in ollama('/api/ps')['models']}
            tags = {m['name']: m for m in ollama('/api/tags')['models']}
            active = loaded.get(args.model, {})
            ollama_model = {'loaded_bytes': active.get('size'), 'loaded_vram_bytes': active.get('size_vram'),
                            'disk_bytes': tags.get(args.model, {}).get('size'), 'digest': tags.get(args.model, {}).get('digest')}
        except (URLError, OSError, KeyError, ValueError):
            pass
    report = {'variant': args.variant, 'model': args.model, 'corpus': corpus, 'summary': summary(records),
              'groups': {k: summary(v) for k, v in groups.items()}, 'wall_s': round(time.perf_counter()-began, 2),
              'process_peak_rss_mib': round(peak_memory_mb(), 2), 'ollama_model_end_snapshot': ollama_model,
              'dataset_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                 for p in (ROOT / 'data/eval/holdout-v2.txt', ROOT / 'data/closed-questions.json')},
              'rows': records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
