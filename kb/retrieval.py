"""Hybrid ranking over an already authorized snapshot."""
from collections import Counter
from functools import lru_cache
import math
import re

from . import latent, semantic
from .llm import ModelError
from .service import lemma

STOP = frozenset('а и в во для за из к ко на о об от перед по при про с со у или я это как что где какой какая какие мне мне-то ли блин черт нахер сука блять бля хуй пиздец'.split())


def tokens(text):
    return [lemma(word) for word in re.findall(r'[a-zа-я0-9]+', text.lower().replace('ё', 'е'))
            if word not in STOP and (len(word) >= 2 or word.isdecimal())]


def ngrams(word):
    word = '^' + word + '$'
    return {word[i:i+3] for i in range(len(word) - 2)}


@lru_cache(maxsize=12)
def index(snapshot):
    bodies = [Counter(tokens(body)) for _, body in snapshot]
    titles = [Counter(tokens(title)) for title, _ in snapshot]
    counts = [body + title + title for body, title in zip(bodies, titles)]
    frequency = Counter(word for row in counts for word in row)
    average = sum(sum(row.values()) for row in counts) / len(snapshot)
    # Trigram neighbors are consulted only for out-of-vocabulary query words.
    neighbors = {}
    for word in frequency:
        if len(word) >= 5 and word.isalpha():
            for gram in ngrams(word):
                neighbors.setdefault(gram, set()).add(word)
    return counts, frequency, average or 1, neighbors, titles


def lexical(rows, query):
    if not rows:
        return []
    counts, frequency, average, neighbors, titles = index(tuple((r['title'], r['text']) for r in rows))
    terms = dict.fromkeys(tokens(query), 1.0)
    for word in tuple(terms):
        if word in frequency or len(word) < 5 or not word.isalpha():
            continue
        grams = ngrams(word)
        candidates = set.union(set(), *(neighbors.get(gram, set()) for gram in grams))
        for candidate in candidates:
            other = ngrams(candidate)
            sim = 2 * len(grams & other) / (len(grams) + len(other))
            # Accept a single substitution even when it destroys three trigrams.
            substitution = len(word) == len(candidate) and sum(a != b for a, b in zip(word, candidate)) == 1
            if sim >= 0.60 or substitution:
                terms.setdefault(candidate, 0.55)
    weights = {word: weight * math.log1p((len(rows)-frequency[word]+0.5)/(frequency[word]+0.5))
               for word, weight in terms.items() if frequency[word]}
    result = []
    for row, counts_row, title in zip(rows, counts, titles):
        norm = 1.2 * (0.25 + 0.75 * sum(counts_row.values()) / average)
        matched = weights.keys() & counts_row.keys()
        score = sum(weights[w] * 2.2 * counts_row[w] / (counts_row[w] + norm) for w in sorted(matched))
        if score:
            result.append((score, 1 + 0.12 * len(matched & title.keys()) + 0.08 * len(matched), row))
    return sorted(result, key=lambda item: (-item[0], item[2]['ref']))


def retrieve(rows, query, mode='hybrid'):
    ranked = lexical(rows, query)
    if mode == 'bm25':
        return [row for _, _, row in ranked]
    scores = {}
    rerank = {}
    found = {}
    for i, (_, boost, row) in enumerate(ranked[:35], 1):
        ref = row['ref']
        scores[ref] = 1 / (12 + i)
        rerank[ref] = boost
        found[ref] = row
    if rows and mode in ('lsa', 'hybrid-lsa', 'dense', 'hybrid'):
        use_latent = mode in ('lsa', 'hybrid-lsa')
        if use_latent or semantic.enabled():
            embeddings = latent if use_latent else semantic
            minimum = 0.30 if use_latent else semantic.THRESHOLD
            try:
                similarities = embeddings.similarities(rows, query)
            except ModelError:
                if mode == 'dense':
                    raise
                # The optional local embedding service does not interrupt hybrid lookup.
                similarities = ()
            pairs = sorted(zip(similarities, rows), key=lambda x: (-x[0], x[1]['ref']))
            stable = [(sim, row) for sim, row in pairs[:25] if sim >= minimum]
            if mode in ('lsa', 'dense'):
                return [row for _, row in stable]
            for i, (_, row) in enumerate(stable, 1):
                ref = row['ref']
                scores[ref] = scores.get(ref, 0) + 1 / (12 + i)
                found[ref] = row
    return [found[ref] for ref in sorted(scores, key=lambda ref: (-scores[ref] * rerank.get(ref, 1), ref))]
