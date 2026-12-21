"""Authenticated HTTP API and the single-page knowledge workspace."""
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sqlite3
from urllib.parse import quote
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from kb.backend import backend
from kb.chat import ChatAssistant, NO_MODEL
from kb.corpus import ROOT, ROLES
from kb.importer import MAX_FILE, import_document
from kb.llm import ModelClient, ModelConfig, ModelError
from kb.store import Store
from kb.users import Users
from kb.workspace import Workspace, doc_key

COOKIE = 'kb_session'
WEB = ROOT / 'web'


class Login(BaseModel):
    username: str = Field(max_length=48)
    password: str = Field(max_length=256)


class Turn(BaseModel):
    question: str = Field(default='', max_length=2000)
    selected: list[str] = Field(default_factory=list, max_length=4)
    regenerate: bool = False
    rev: int = Field(ge=0)


class ChatPatch(BaseModel):
    title: str | None = Field(default=None, max_length=80)
    selected: list[str] | None = Field(default=None, max_length=4)
    rev: int = Field(ge=0)


class NewUser(Login):
    profile: str


class Profile(BaseModel):
    profile: str


class Review(BaseModel):
    approve: bool
    comment: str = Field(default='', max_length=1000)


def session_response(request, token):
    response = JSONResponse({'ok': True})
    response.set_cookie(COOKIE, token, max_age=4 * 3600, httponly=True,
                        secure=request.url.scheme == 'https', samesite='strict')
    return response


def safe_document(row):
    return {'ref': row['ref'], 'key': doc_key(row), 'title': row['title'],
            'version': row['version'], 'area': row['area'], 'private': bool(row.get('private')),
            'page': row.get('page'), 'heading': row.get('heading') or row['key']}


def file_content(name, content, mime):
    return Response(content, media_type=mime, headers={
        'Content-Disposition': "attachment; filename*=UTF-8''" + quote(name, safe=''),
        'X-Content-Type-Options': 'nosniff',
    })


def event(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n'


def create_app(store=None, engine=None, model=None):
    load_dotenv(ROOT / '.env', override=False)
    demo = os.getenv('KB_DEMO_MODE', 'false').lower() == 'true'

    @asynccontextmanager
    async def lifespan(app):
        database = store or Store(os.getenv('KB_DB', '.local/demo-handbook.sqlite') if demo else None, extended=True)
        app.state.store = database
        app.state.users = Users(database.path)
        app.state.workspace = Workspace(database, engine or backend(), search_only=True)
        configured = ModelConfig.from_env()
        try:
            client = model or ModelClient(configured)
        except ModelError:
            client = None
        app.state.assistant = ChatAssistant(app.state.workspace, client)
        app.state.config = configured
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.mount('/assets', StaticFiles(directory=WEB), name='assets')

    @app.middleware('http')
    async def protect(request, call_next):
        if request.url.path.startswith('/api/') and request.method not in ('GET', 'HEAD', 'OPTIONS'):
            if request.headers.get('x-kb-client') != 'web' or request.headers.get('sec-fetch-site') == 'cross-site':
                return JSONResponse({'detail': 'Запрос не подтверждён'}, status_code=403)
            raw_length = request.headers.get('content-length')
            limit = 4 * MAX_FILE + 65536 if request.headers.get('content-type', '').startswith('multipart/') else 16384
            if raw_length is None and request.headers.get('transfer-encoding'):
                return JSONResponse({'detail': 'Укажите размер запроса'}, status_code=411)
            if raw_length and (not raw_length.isdecimal() or int(raw_length) > limit):
                return JSONResponse({'detail': 'Запрос слишком большой'}, status_code=413)
        response = await call_next(request)
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
            "connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        if request.url.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_fields(_request, _error):
        return JSONResponse({'detail': 'Проверьте значения полей и попробуйте снова.'}, status_code=422)

    @app.exception_handler(ValueError)
    async def invalid(_request, error):
        return JSONResponse({'detail': str(error)}, status_code=400)

    @app.exception_handler(PermissionError)
    async def denied(_request, error):
        return JSONResponse({'detail': str(error)}, status_code=403)

    def identity(request: Request):
        account = app.state.users.session(request.cookies.get(COOKIE))
        if not account:
            raise HTTPException(401, 'Войдите, чтобы продолжить')
        return account

    def lead(account=Depends(identity)):
        if account['profile'] != 'lead':
            raise HTTPException(403, 'Раздел доступен тимлиду')
        return account

    def keys(account):
        return account['username'], account['profile']

    def thread(account, identifier):
        current = app.state.store.chat_read(*keys(account), identifier)
        if current is None:
            raise HTTPException(404, 'Диалог недоступен')
        return current

    def access_snapshot(account):
        owner, role = keys(account)
        workspace = app.state.workspace
        available = workspace.context(role, owner, None, ())
        active = {r['ref'] for r in available}
        documents = {doc_key(r) for r in workspace.documents(role, owner, versions=True)}
        return active, documents

    def safe_thread(account, data):
        owner, role = keys(account)
        active, documents = access_snapshot(account)
        turns = []
        for turn in data['messages']:
            refs = {item['ref'] for item in turn['result'].get('sources', ())}
            selection = set(turn.get('selected', ()))
            archived = {r['ref'] for r in app.state.workspace.context(role, owner, None, selection)} if selection and refs - active else set()
            if selection <= documents and refs <= (active | archived):
                turns.append(turn)
            else:
                turns.append({'question': turn['question'], 'selected': [], 'unavailable': True,
                              'result': {'kind': 'missing', 'text': 'Источники этого ответа изменились или стали недоступны.',
                                         'sources': [], 'blocks': []}})
        return {**data, 'messages': turns, 'selected': [key for key in data['selected'] if key in documents]}

    def public_thread(account, identifier, data):
        visible = safe_thread(account, data)
        return {'id': identifier, **{k: v for k, v in visible.items() if k != 'messages'},
                'messages': [{k: v for k, v in turn.items() if k not in ('stats', 'situation')} for turn in visible['messages']]}

    def check_selection(account, selection):
        owner, role = keys(account)
        allowed = {doc_key(r) for r in app.state.workspace.documents(role, owner, versions=True)}
        if not set(selection) <= allowed:
            raise HTTPException(404, 'Один из документов недоступен')
        return list(dict.fromkeys(selection))

    @app.get('/')
    def index():
        return FileResponse(WEB / 'index.html')

    @app.get('/health')
    def health():
        return PlainTextResponse('ok')

    @app.get('/api/session')
    def session(request: Request):
        account = app.state.users.session(request.cookies.get(COOKIE))
        return {'account': account, 'roles': ROLES, 'demo': demo}

    @app.post('/api/login')
    def login(payload: Login, request: Request):
        token = app.state.users.login(payload.username, payload.password)
        if not token:
            raise HTTPException(401, 'Неверный логин или пароль')
        app.state.users.logout(request.cookies.get(COOKIE))
        return session_response(request, token)

    @app.post('/api/demo/{profile}')
    def demo_login(profile: str, request: Request):
        if not demo or profile not in ROLES:
            raise HTTPException(404)
        name = 'demo-' + profile
        try:
            app.state.users.create(name, os.urandom(24).hex(), profile)
        except sqlite3.IntegrityError:
            pass
        app.state.users.logout(request.cookies.get(COOKIE))
        return session_response(request, app.state.users.open_session(name))

    @app.post('/api/logout')
    def logout(request: Request):
        app.state.users.logout(request.cookies.get(COOKIE))
        response = Response(status_code=204)
        response.delete_cookie(COOKIE, samesite='strict')
        return response

    @app.get('/api/chats')
    def chats(account=Depends(identity)):
        db = app.state.store
        owner, role = keys(account)
        revision = app.state.workspace.revision(role, owner)
        db.migrate_chats(owner, role, revision)
        return [{'id': identifier, 'title': body['title'], 'updated_at': body['updated_at']}
                for identifier, body in db.chat_list(owner, role)]

    @app.post('/api/chats', status_code=201)
    def create_chat(account=Depends(identity)):
        identifier, body = app.state.store.chat_create(*keys(account))
        return {'id': identifier, **body}

    @app.get('/api/chats/{identifier}')
    def load_chat(identifier: str, account=Depends(identity)):
        return public_thread(account, identifier, thread(account, identifier))

    @app.patch('/api/chats/{identifier}')
    def patch_chat(identifier: str, payload: ChatPatch, account=Depends(identity)):
        thread(account, identifier)
        changes = {}
        if payload.title is not None:
            if not payload.title.strip():
                raise HTTPException(400, 'Укажите название диалога')
            changes['title'] = payload.title.strip()
        if payload.selected is not None:
            changes['selected'] = check_selection(account, payload.selected)
        body = app.state.store.chat_update(*keys(account), identifier, payload.rev, changes)
        if body is None:
            raise HTTPException(409, 'Диалог изменился. Откройте его снова.')
        return public_thread(account, identifier, body)

    @app.delete('/api/chats/{identifier}', status_code=204)
    def delete_chat(identifier: str, account=Depends(identity)):
        if not app.state.store.chat_delete(*keys(account), identifier):
            raise HTTPException(404, 'Диалог недоступен')

    @app.post('/api/chats/{identifier}/turns')
    def respond(identifier: str, payload: Turn, request: Request, account=Depends(identity)):
        original = thread(account, identifier)
        if payload.rev != original['rev']:
            raise HTTPException(409, 'Диалог изменился. Откройте его снова.')
        owner, role = keys(account)
        selected = check_selection(account, payload.selected)
        visible = safe_thread(account, original)
        if payload.regenerate:
            if not visible['messages'] or visible['messages'][-1].get('unavailable'):
                raise HTTPException(400, 'Ответ недоступен для повтора')
            question = visible['messages'][-1]['question']
            selected = visible['messages'][-1]['selected']
            raw_turns = original['messages'][:-1]
            history = visible['messages'][:-1]
        else:
            question = payload.question.strip()
            raw_turns = original['messages']
            history = visible['messages']
        if not question:
            raise HTTPException(400, 'Введите сообщение')
        revision = app.state.workspace.revision(role, owner)
        token = request.cookies.get(COOKIE)

        def reply():
            try:
                for chunk in app.state.assistant.stream(role, owner, question,
                                                       [t for t in history if not t.get('unavailable')], selected):
                    if 'stage' in chunk:
                        yield event(chunk)
                    else:
                        answer = chunk
            except (OSError, ModelError, RuntimeError, ImportError):
                yield event({'error': NO_MODEL})
                return
            if (app.state.users.session(token) != account or
                    app.state.workspace.revision(role, owner) != revision or
                    any(app.state.workspace.read(role, owner, src['ref']) is None for src in answer['result']['sources'])):
                yield event({'error': 'Доступ к источникам изменился. Отправьте запрос снова.'})
                return
            turn = {'question': question, 'selected': selected, **answer}
            changes = {'messages': [*raw_turns, turn][-40:], 'selected': selected}
            if not raw_turns and not payload.regenerate and original['title'] == 'Новый диалог':
                changes['title'] = ' '.join(question.split())[:72]
            saved = app.state.store.chat_update(owner, role, identifier, original['rev'], changes)
            if saved is None:
                yield event({'error': 'Диалог изменился в другой вкладке. Откройте его снова.'})
                return
            yield event({'chat': public_thread(account, identifier, saved)})

        return StreamingResponse(reply(), media_type='application/x-ndjson',
                                 headers={'X-Accel-Buffering': 'no', 'Cache-Control': 'no-store'})

    @app.get('/api/documents')
    def documents(archives: bool = False, account=Depends(identity)):
        owner, role = keys(account)
        return [safe_document(row) for row in app.state.workspace.documents(role, owner, versions=archives)]

    async def read_uploads(request, field, maximum):
        async with request.form(max_files=maximum, max_fields=16, max_part_size=8192) as form:
            uploads = form.getlist(field)
            if not 1 <= len(uploads) <= maximum or not all(isinstance(item, UploadFile) and item.filename for item in uploads):
                raise HTTPException(400, 'Выберите файлы для загрузки')
            files = [(Path(item.filename.replace('\\', '/')).name, await item.read(MAX_FILE + 1)) for item in uploads]
            if any(not 0 < len(data) <= MAX_FILE for _, data in files):
                raise HTTPException(400, 'Размер файла должен быть от 1 байта до 5 МиБ')
            return files, {key: value for key, value in form.multi_items() if isinstance(value, str)}

    @app.post('/api/documents/private', status_code=201)
    async def upload(request: Request, account=Depends(identity)):
        owner, role = keys(account)
        files, _ = await read_uploads(request, 'files', 4)

        def save():
            imported = []
            for name, data in files:
                meta = {'id': 'personal', 'rule': 'personal', 'title': Path(name).stem[:180],
                        'roles': [role], 'version': 1, 'priority': 50, 'area': 'личные', 'contact': 'Автор загрузки'}
                doc = import_document(name, data, meta)
                # Isolate uploaded policy labels even for structured files.
                doc = {**doc, 'area': 'личные', 'rule': uuid4().hex,
                       'sections': [{k: v for k, v in section.items() if k != 'topic'} for section in doc['sections']]}
                imported.append((doc, name, data))
            ids = app.state.store.upload_private_batch(owner, role, imported)
            rows = app.state.workspace.documents(role, owner)
            by_id = {r['id']: r for r in rows}
            return [safe_document(by_id[i]) for i in ids]

        return await run_in_threadpool(save)

    @app.delete('/api/documents/private/{identifier}', status_code=204)
    def remove_document(identifier: str, account=Depends(identity)):
        owner, role = keys(account)
        if not any(r['id'] == identifier and r.get('private') for r in app.state.workspace.documents(role, owner)):
            raise HTTPException(404, 'Документ недоступен')
        app.state.store.delete_private(owner, identifier)

    def source_row(ref, account):
        owner, role = keys(account)
        row = app.state.workspace.read(role, owner, ref)
        if row is None:
            raise HTTPException(404, 'Раздел недоступен')
        return row

    @app.get('/api/sources')
    def read_source(ref: str, account=Depends(identity)):
        row = source_row(ref, account)
        owner, role = keys(account)
        sections = app.state.workspace.context(role, owner, None, [doc_key(row)])
        return {**safe_document(row), 'text': row['text'], 'contact': row['contact'],
                'sections': [safe_document(item) for item in sections]}

    @app.get('/api/sources/download')
    def download(ref: str, account=Depends(identity)):
        row = source_row(ref, account)
        owner, role = keys(account)
        original = app.state.workspace.original(role, owner, ref)
        if original:
            name, content = original
            return file_content(name, content, 'application/octet-stream')
        sections = app.state.workspace.context(role, owner, None, [doc_key(row)])
        if not sections:
            raise HTTPException(404, 'Документ недоступен')
        text = '\n\n'.join(item['text'] for item in sections)
        return file_content(doc_key(row) + '.txt', text.encode(), 'text/plain; charset=utf-8')

    @app.post('/api/proposals', status_code=201)
    async def propose(request: Request, account=Depends(identity)):
        owner, role = keys(account)
        files, fields = await read_uploads(request, 'file', 1)
        name, raw = files[0]

        def save():
            meta = {'id': fields.get('identifier'), 'title': fields.get('title'), 'rule': fields.get('rule'),
                    'area': fields.get('area'), 'contact': fields.get('contact'),
                    'version': int(fields.get('version') or 1), 'priority': int(fields.get('priority') or 30),
                    'roles': fields.get('roles', role).split(',')}
            document = import_document(name, raw, meta)
            return {'id': app.state.store.propose(document, role, author=owner, original=(name, raw))}

        return await run_in_threadpool(save)

    @app.get('/api/reviews')
    def reviews(account=Depends(lead)):
        owner, role = keys(account)
        rows = app.state.workspace.context(role, owner, None, ())
        output = app.state.store.reviews(role)
        for review in output:
            doc = review['document']
            topics = {r.get('topic') for r in doc['sections'] if r.get('topic')}
            review['related'] = [safe_document(r) for r in rows if r['area'] == doc['area'] and
                                 (r['rule'] == doc['rule'] or r.get('topic') in topics)][:12]
        return output

    @app.post('/api/reviews/{number}', status_code=204)
    def review(number: int, payload: Review, account=Depends(lead)):
        owner, role = keys(account)
        if payload.approve:
            app.state.store.approve(number, role, reviewer=owner)
        else:
            app.state.store.reject(number, role, payload.comment, reviewer=owner)

    @app.get('/api/users')
    def directory(account=Depends(lead)):
        return app.state.users.directory()

    @app.post('/api/users', status_code=201)
    def create_user(payload: NewUser, account=Depends(lead)):
        if demo:
            raise HTTPException(403, 'Управление аккаунтами доступно за пределами демонстрации')
        try:
            app.state.users.create(payload.username, payload.password, payload.profile)
        except sqlite3.IntegrityError:
            raise HTTPException(409, 'Такой логин уже существует') from None
        return {'username': payload.username}

    @app.patch('/api/users/{username}', status_code=204)
    def update_user(username: str, payload: Profile, account=Depends(lead)):
        if demo or account['username'] == username:
            raise HTTPException(403, 'Эту роль нельзя изменить из текущей учётной записи')
        app.state.users.change_profile(username, payload.profile)

    @app.get('/api/technical')
    def technical(identifier: str | None = None, account=Depends(identity)):
        config = app.state.config
        stats = []
        if identifier:
            current = safe_thread(account, thread(account, identifier))
            stats = [turn['stats'] for turn in current['messages'] if 'stats' in turn]
        return {'provider': config.provider, 'model': config.model, 'local_api': config.local_api,
                'search': os.getenv('KB_BACKEND', 'local'), 'semantic': os.getenv('KB_SEMANTIC', '0'),
                'recent': stats[-10:]}

    return app


app = create_app()
