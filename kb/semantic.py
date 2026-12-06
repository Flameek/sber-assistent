"""Смысловой поиск (эмбеддинги) — запасной шаг, когда словарь операций и TF-IDF не узнали вопрос.

Пример: «Что нужно, чтобы меня пустили в реестр?» — ни одно слово не совпадает с инструкцией
«Доступ к реестру», но по смыслу это она. Эмбеддинги находят самый близкий раздел; если сходство
выше порога, берётся его операция, и дальше работают обычные проверки: права, приоритеты, конфликты.

Включается переменной KB_SEMANTIC=1 (по умолчанию выключено). Нужен пакет из requirements-ml.txt.
Модель скачивается один раз в кэш Hugging Face, дальше всё работает без интернета.
"""
from functools import lru_cache
from collections import OrderedDict
import os
from threading import RLock

MODEL_NAME = os.getenv('KB_EMBED_MODEL', 'deepvk/USER-base')
# Подобран scripts/tune_semantic.py на настроечных вопросах (не на закрытом наборе):
# середина участка 0.51–0.53 с наименьшей ценой ошибок для deepvk/USER-base.
THRESHOLD = float(os.getenv('KB_SEMANTIC_THRESHOLD', '0.52'))

_passages = OrderedDict()
_passages_lock = RLock()


def enabled():
    return os.getenv('KB_SEMANTIC', '0') == '1'


@lru_cache(maxsize=1)
def model():
    # Импорт внутри функции: без включённого режима PyTorch вообще не загружается.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device=os.getenv('KB_EMBED_DEVICE', 'cpu'))


def encode(texts, prefix):
    if not MODEL_NAME.startswith('ollama:'):
        return model().encode([prefix + text for text in texts], normalize_embeddings=True, prompt='')
    from .llm import ModelClient, ModelConfig, ModelError

    client = ModelClient(ModelConfig(base_url=os.getenv('LLM_BASE_URL', 'http://127.0.0.1:11434/v1'), timeout=12))
    url = client.config.base_url.rstrip('/').removesuffix('/v1') + '/api/embed'
    options = {'num_gpu': 0} if os.getenv('KB_EMBED_DEVICE', 'cpu') == 'cpu' else {}
    vectors = []
    for start in range(0, len(texts), 16):
        batch = texts[start:start + 16]
        result = client.request(url, {'model': MODEL_NAME.removeprefix('ollama:'), 'input': batch, 'options': options})
        rows = result.get('embeddings') if isinstance(result, dict) else None
        if not isinstance(rows, list) or len(rows) != len(batch):
            raise ModelError('Модель поиска вернула некорректные векторы.')
        vectors.extend(rows)
    return vectors


def encode_query(question):
    # Do not keep previous chat messages in a global cache.
    return encode([question], 'query: ')[0]


def similarities(rows, question):
    """Косинусная близость вопроса к каждому разделу, в том же порядке, что rows."""
    import numpy as np

    texts = [r['title'] + '. ' + r['text'] for r in rows]
    personal = {text for row, text in zip(rows, texts) if row.get('private')}
    with _passages_lock:
        new = [t for t in dict.fromkeys(texts) if t in personal or t not in _passages]
        fresh = {}
        if new:
            fresh = dict(zip(new, encode(new, 'passage: ')))
            _passages.update((t, v) for t, v in fresh.items() if t not in personal)
        passages = np.array([fresh[t] if t in fresh else _passages[t] for t in texts])
        for text in dict.fromkeys(texts):
            if text in personal:
                continue
            _passages.move_to_end(text)
        while len(_passages) > 1600:
            _passages.popitem(last=False)
    return passages @ encode_query(question)


def best_match(rows, question):
    """Самый близкий по смыслу раздел среди разрешённых rows: (раздел, сходство)."""
    if not rows:
        return None, 0.0
    scores = similarities(rows, question)
    best = max(range(len(rows)), key=lambda i: scores[i])
    return rows[best], float(scores[best])
