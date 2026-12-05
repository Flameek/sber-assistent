"""Corpus-trained latent semantic embeddings, without external models or training labels."""
from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=5)
def fit(documents):
    import numpy as np
    from .retrieval import tokens

    counts = [Counter(tokens(text)) for text in documents]
    df = Counter(term for row in counts for term in row)
    terms = {term: i for i, term in enumerate(sorted(df))}
    idf = np.array([1 + np.log((len(counts)+1)/(df[t]+1)) for t in terms], dtype=np.float32)
    matrix = np.zeros((len(counts), len(terms)), dtype=np.float32)
    for i, row in enumerate(counts):
        for term, n in row.items():
            matrix[i, terms[term]] = 1 + np.log(n)
    matrix *= idf
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
    eigenvalues, vectors = np.linalg.eigh(matrix @ matrix.T)
    valid = [i for i in np.argsort(eigenvalues)[::-1][:48] if eigenvalues[i] > 1e-5]
    left = vectors[:, valid]
    singular = np.sqrt(eigenvalues[valid])
    projection = (matrix.T @ left) / singular
    embeddings = left * singular
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
    return terms, idf, projection, embeddings


def similarities(rows, query):
    import numpy as np
    from .retrieval import tokens

    docs = tuple(r['title'] + '. ' + r.get('heading', '') + ' ' + r['text'] for r in rows)
    vocabulary, idf, projection, embeddings = fit(docs)
    terms = Counter(tokens(query))
    encoded = np.zeros(len(vocabulary), dtype=np.float32)
    for term, n in terms.items():
        if term in vocabulary:
            encoded[vocabulary[term]] = 1 + np.log(n)
    vector = (encoded * idf) @ projection
    norm = np.linalg.norm(vector)
    return embeddings @ vector / norm if norm > 1e-8 else np.zeros(len(docs))
