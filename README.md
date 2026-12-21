# Ассистент базы знаний ИБ

Единый чат для рабочих процедур и документов. В учебной базе используются синтетические материалы. Поиск по разрешённым инструкциям работает внутри чата, а выбор поискового алгоритма доступен в технических сценариях оценки.

[Главный отчёт по ml-v2 с презентацией](docs/Sber-Assistant-ML-v2-report.pdf)

## Запуск

Нужны Python 3.12 и Ollama с поддержкой Qwen 3.5. Для замеров использовали Ollama 0.40.15.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen3.5:4b
export LLM_PROVIDER=local LLM_LOCAL_API=ollama LLM_MODEL=qwen3.5:4b
python -m kb.users create teacher --profile lead
python run_local.py
```

Откройте `http://127.0.0.1:8501` и войдите под созданной учётной записью. Если Ollama запускается вручную, в отдельном терминале выполните `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`. При запуске как службы задайте контекст в её окружении. После первого запроса проверьте размер контекста и размещение модели через `ollama ps`. В PowerShell активируйте окружение через `.\.venv\Scripts\Activate.ps1` и задайте переменные с помощью `$env:`.

Команда `python run_local.py --demo` открывает выбор учебной роли на отдельной SQLite-базе по умолчанию. Для демонстрации используйте только синтетические данные. [Работа с чатом и документами](docs/ml-v2.md)

## Проверки

```bash
python -m unittest discover -s tests -q
python scripts/check_chat_quality.py --search --out .local/chat-search.json
python scripts/check_chat_quality.py --out .local/chat-model.json
python scripts/defense_check.py --out .local/defense-model.json
```

`check_chat_quality.py` без флагов проходит независимые многоходовые сценарии чата. В отчёте указаны результаты, подтверждённые ссылки, показатели этапов и задержка. `--journey network` запускает отдельный сценарий, `--require-model` требует модельных ответов на все рабочие вопросы. `--search` оценивает поисковый инструмент отдельно. `defense_check.py` проверяет прежний контур выбора выдержек, импорта и ACL.

Для составных вопросов, изменения обстоятельств, исправления прежнего ответа и каталога используйте `python scripts/check_dialogue.py --suite independent` и `python scripts/check_dialogue.py --suite holdout`.
Для повседневных рабочих диалогов и сравнения поисковых методов используйте `python scripts/check_workday.py --out .local/workday.json`.
Текущая архитектура, результаты на RTX 3070 и команды для сравнения приведены в [отчёте о стабилизации](docs/workday-stability.md).

Браузерную приёмку запускайте на отдельном стенде с тестовыми пользователями:

```bash
python -m pip install playwright==1.65.3
export KB_DB="$(mktemp -d)/chat-ui.sqlite"
export KB_DEMO_MODE=false KB_BACKEND=local KB_SEMANTIC=0
python -c "from kb.users import Users; db=Users(); db.create('defense-owner','temporary-fixture-password','ib'); db.create('defense-stranger','temporary-fixture-password','ib'); db.create('defense-lead','temporary-fixture-password','lead')"
python run_local.py --port 8502 &
export KB_DEMO_URL=http://127.0.0.1:8502
# Для системного Chromium вместо Chrome задайте KB_CHROMIUM_EXECUTABLE=/usr/bin/chromium.
python scripts/verify_v2_ui.py
python scripts/verify_v2_ui.py --mobile
python scripts/verify_v2_ui.py --management
python scripts/verify_v2_ui.py --ai
```

Браузерный сценарий проверяет вход, загрузку двух файлов, историю, копирование и повтор ответа, открытие и скачивание источника, изоляцию между аккаунтами и смену темы. Можно сохранить снимки через `--screenshots /tmp/kb-ui`. [Архитектура и отчёт](docs/chat-architecture.md)

## Elasticsearch и исходное ТЗ

```bash
docker compose up --build --wait
docker compose exec ollama ollama pull qwen3.5:4b
docker compose exec app python -m kb.users create teacher --profile ib
docker compose exec -e KB_TEST_ES=1 app python -m unittest discover -s tests -v
python -m kb.evaluate --split holdout
python -m kb.evaluate --split regression
```

Контейнер приложения использует FastAPI и Uvicorn. На хосте порт доступен через loopback. Elasticsearch с выключенной встроенной аутентификацией доступен только во внутренней Docker-сети. Контейнер Ollama по умолчанию рассчитан на CPU. Для замера RTX 3070 запустите Ollama на хосте. Смысловой поиск опционален через `KB_SEMANTIC=1` и `requirements-ml.txt`. [Переменные окружения](.env.example)

[История предыдущей приёмки](docs/defense-report.md) · [Сравнение моделей и retrieval](docs/ml-v2-report.md)
