"""Streamlit UI for a model-backed, access-scoped internal knowledge assistant."""
import importlib.util
import json
from uuid import uuid4
import os
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

from kb.backend import backend
from kb.corpus import ROLES, chunks
from kb.importer import import_document
from kb.llm import ModelClient, ModelConfig, ModelError
from kb.rag import Assistant
from kb.workspace import Workspace, doc_key
from kb.store import Store
from kb.users import Users

load_dotenv(Path(__file__).with_name('.env'), override=False)
st.set_page_config(page_title='Ассистент ИБ', layout='wide')
st.html('<style>[data-testid=stText] { white-space: pre-wrap; overflow-wrap: anywhere; }</style>')
PROFILES = ROLES  # тимлид — старшая роль в общем списке
AREAS = {'реестр': 'Реестр инцидентов', 'siem': 'Учебная SIEM', 'vpn': 'Учебный VPN'}
store = Store(extended=True)
users = Users(store.path)
demo = os.getenv('KB_DEMO_MODE', 'false').lower() == 'true'

if demo:
    profile = st.sidebar.selectbox('Учебный профиль', list(PROFILES), format_func=PROFILES.get)
    username = 'demo-' + profile
    st.sidebar.caption('Демонстрационный режим · только вымышленные данные')
else:
    identity = users.session(st.session_state.get('auth_token'))
    if identity is None:
        st.title('Вход в базу знаний')
        st.caption('Ассистент для сотрудников учебного банка')
        with st.form('login'):
            login = st.text_input('Логин', max_chars=48)
            password = st.text_input('Пароль', type='password', max_chars=256)
            submitted = st.form_submit_button('Войти')
        if submitted:
            token = users.login(login, password)
            if token:
                st.session_state.clear()
                st.session_state['auth_token'] = token
                st.rerun()
            else:
                st.error('Неверные данные для входа.')
        st.info('Первого пользователя создаёт администратор командой python -m kb.users create LOGIN --profile lead.')
        st.stop()
    username, profile = identity['username'], identity['profile']
    st.sidebar.text(username)
    st.sidebar.caption(PROFILES[profile])
    if st.sidebar.button('Выйти'):
        users.logout(st.session_state.get('auth_token'))
        st.session_state.clear()
        st.rerun()
reader = profile  # права старших ролей включают права младших (kb/corpus.py)
all_rows = chunks(store.published())
areas = sorted({r['area'] for r in all_rows if reader in r['roles']}, key=lambda value: (value != 'реестр', value))
if not areas:
    st.info('Для вашего профиля нет опубликованных инструкций.')
    st.stop()
mode = st.sidebar.radio('Режим ответа', ['ИИ-ответ', 'Поиск по инструкциям', 'Классический поиск (ТЗ)'])
classic = mode == 'Классический поиск (ТЗ)'
area = st.sidebar.selectbox('Система', ([None] if not classic else []) + areas,
                            format_func=lambda value: AREAS.get(value, value) if value else 'Вся база знаний')
st.session_state['active_area'] = area

@st.cache_resource
def engine():
    return backend()

@st.cache_resource
def model_client(config):
    return ModelClient(config)

config = ModelConfig.from_env()
workspace = Workspace(store, engine(), search_only=True)
revision = workspace.revision(reader, username)
def conversation_scope(revision):
    return json.dumps([profile, mode, area, revision, config.provider, config.model], ensure_ascii=False)


scope = conversation_scope(revision)
if st.session_state.get('scope') != (username, scope):
    st.session_state['scope'] = (username, scope)
    for key in ('thread', 'active_docs', 'upload'):
        st.session_state.pop(key, None)
if pending := st.session_state.pop('open_after_upload', None):
    if pending['scope'] == (username, scope):
        st.session_state['thread'] = pending['thread']
        st.session_state['active_docs'] = pending['selected']
        st.session_state['attached_name'] = pending['name']
threads = dict(store.conversations(username, scope)) if not demo else st.session_state.setdefault('demo_history', {}).setdefault((username, scope), {})
if st.sidebar.button('Новый диалог', use_container_width=True):
    st.session_state.pop('thread', None)
    st.session_state.pop('active_docs', None)
    st.query_params.pop('source', None)
    st.rerun()
for thread_id, thread in list(threads.items())[:25]:
    if st.sidebar.button(thread['messages'][0]['question'][:44], key=f'thread-{thread_id}', use_container_width=True):
        st.session_state['thread'] = thread_id
        st.session_state['active_docs'] = thread['selected']
        st.query_params.pop('source', None)
        st.rerun()
thread_id = st.session_state.setdefault('thread', uuid4().hex)
messages = threads.get(thread_id, {}).get('messages', [])
st.sidebar.caption('Локальный поиск' if mode != 'ИИ-ответ' else
                   'GigaChat · только общие учебные источники' if config.provider == 'gigachat' else 'Локальная модель')
st.title('Ассистент базы знаний ИБ')


def location(row):
    items = [f"Версия {row['version']}", row.get('heading') or row['key']]
    if row.get('page'):
        items.append(f"стр. {row['page']}")
    return ' · '.join(items)


def add_document(key):
    active = st.session_state.get('active_docs', [])
    if len(active) < 4 and key not in active:
        st.session_state['active_docs'] = [*active, key]


FILE_TYPES = ['pdf', 'docx', 'txt', 'md', 'json']
chat_files = not demo and not classic and (mode != 'ИИ-ответ' or config.provider == 'local')


def attach_private(file):
    content = file.getvalue()
    metadata = {'id': 'personal', 'rule': 'personal', 'version': 1, 'priority': 50,
                'title': Path(file.name).stem[:180], 'contact': 'Автор загрузки',
                'roles': [reader], 'area': area or 'личные'}
    doc = import_document(file.name, content, metadata)
    identifier = store.upload_private(username, reader, {**doc, 'rule': uuid4().hex, 'area': metadata['area']},
                                      file.name, content)
    before, after = workspace.revision(reader, username, added=identifier)
    next_scope = conversation_scope(after)
    if revision == before:
        store.advance_conversations(username, reader, before, after)
    st.session_state['open_after_upload'] = {
        'scope': (username, next_scope), 'thread': thread_id if revision == before else uuid4().hex,
        'selected': [identifier + '@1'], 'name': Path(file.name).name,
    }
    st.query_params.pop('source', None)
    if revision != before:
        st.rerun()
    return identifier + '@1', after, next_scope


def show_answer(result, key):
    if result.get('delivery') == 'fallback':
        st.caption('Выдержка из инструкции')
    st.text(result['text'])
    for index, source in enumerate(result['sources']):
        available = workspace.read(reader, username, source['ref'])
        if available is None:
            continue
        with st.expander(available['title'] + ' · ' + location(available)):
            st.text(source.get('quote', available['text']))
            left, right = st.columns(2)
            if left.button('Открыть раздел инструкции', key=f'{key}-src-{index}'):
                st.query_params['source'] = source['ref']
                st.rerun()
            if not classic:
                right.button('Обсудить документ', key=f'{key}-pick-{index}', on_click=add_document,
                             args=(doc_key(available),))
    if alternatives := result.get('matches'):
        with st.expander('Близкие фрагменты для самостоятельной проверки'):
            for i, ref in enumerate(alternatives):
                available = workspace.read(reader, username, ref)
                if available and st.button(available['title'] + ' · ' + location(available), key=f'{key}-similar-{i}'):
                    st.query_params['source'] = ref
                    st.rerun()
    if result.get('explanation'):
        with st.expander('Как выбраны источники'):
            st.text(result['explanation'])
    st.caption(f"{result['model']} · {result['elapsed_ms']/1000:.2f} с")

names = ['Помощник', 'Документы'] + (['Согласование'] if profile == 'lead' else [])
tabs = st.tabs(names)
with tabs[0]:
    options = {doc_key(row): row for row in workspace.documents(reader, username, versions=True)
               if area is None or row['area'] == area}
    active = [key for key in st.session_state.get('active_docs', []) if key in options]
    if active != st.session_state.get('active_docs', []):
        st.session_state['active_docs'] = active
    selected = st.multiselect('Документы в диалоге', options, key='active_docs', max_selections=4,
                              format_func=lambda key: f"{options[key]['title']} · v{options[key]['version']}",
                              placeholder='Вся база знаний' if area is None else AREAS.get(area, area)) if not classic else []
    ref = st.query_params.get('source')
    if ref:
        row = workspace.read(reader, username, ref)
        with st.expander('Открытый источник', expanded=True):
            if row:
                st.subheader(row['title'])
                st.caption(location(row) + ' · ' + row['contact'])
                st.text(row['text'])
                original = workspace.original(reader, username, ref)
                if original:
                    name, content = original
                    st.download_button('Скачать оригинал', content, file_name=name, mime='application/octet-stream')
                    if (name.lower().endswith('.pdf') and importlib.util.find_spec('streamlit_pdf')
                            and st.checkbox('Показать PDF', key='pdf-' + ref)):
                        st.pdf(content, height=650, key='preview-' + ref)
                else:
                    document = workspace.context(reader, username, None, [doc_key(row)])
                    st.download_button('Скачать текст документа', '\n\n'.join(r['text'] for r in document),
                                       file_name=doc_key(row) + '.txt', mime='text/plain')
                st.selectbox('Разделы документа', [r['ref'] for r in workspace.context(reader, username, None, [doc_key(row)])],
                             key='navigator-' + ref, index=None, on_change=lambda: st.query_params.update(
                                 source=st.session_state.get('navigator-' + ref) or ref))
            else:
                st.info('Раздел недоступен.')
    if name := st.session_state.pop('attached_name', None):
        st.success(f'Файл «{name}» добавлен в диалог.')
    if not messages:
        st.markdown('Спросите о рабочей процедуре или выберите документы для сравнения.')
    for number, item in enumerate(messages):
        with st.chat_message('user'):
            st.text(item['question'])
            if item.get('attachment'):
                st.caption(item['attachment'])
        with st.chat_message('assistant'):
            show_answer(item['result'], f'history-{number}')
    if chat_files:
        st.caption('Прикрепить личный файл · PDF, DOCX, TXT, MD, JSON · до 5 МиБ. '
                   'При отправке он станет источником для следующих вопросов в диалоге.')
    value = st.chat_input('Вопрос по базе знаний', max_chars=2000, accept_file=chat_files, file_type=FILE_TYPES)
    if value:
        question = (value.text if chat_files else value).strip()
        attachment = None
        try:
            if chat_files and value.files:
                file = value.files[0]
                key, revision, scope = attach_private(file)
                selected = [key]
                attachment = Path(file.name).name
                if not question:
                    st.rerun()
            if question:
                model = model_client(config) if mode == 'ИИ-ответ' else None
                with st.spinner('Ищу источники…'):
                    if classic:
                        result = Assistant(store, engine(), search_only=True).ask(reader, question, area, messages)
                    else:
                        result = Workspace(store, engine(), model, search_only=model is None).ask(
                            reader, question, area, messages, owner=username, selected=selected)
                if workspace.revision(reader, username) != revision:
                    st.rerun()
                turn = {'question': question, 'result': result, 'selected': list(selected), 'attachment': attachment}
                thread = {'messages': [*messages, turn][-40:], 'selected': selected}
                if demo:
                    threads[thread_id] = thread
                else:
                    store.save_conversation(username, scope, thread_id, thread)
                st.rerun()
        except (ModelError, PermissionError) as error:
            st.error(str(error))
        except ValueError as error:
            st.error(str(error))
        except ImportError:
            st.error('Смысловая модель недоступна. Установите requirements-ml.txt или задайте KB_SEMANTIC=0.')
        except (OSError, RuntimeError):
            st.error('Не удалось обработать вопрос. Проверьте поисковый сервис и настройки.')

with tabs[1]:
    st.subheader('Библиотека')
    keyword = st.text_input('Найти по названию или идентификатору').strip().casefold()
    include_old = st.checkbox('Показать архивные версии')
    visible = [r for r in workspace.documents(reader, username, versions=include_old)
               if keyword in (r['title'] + ' ' + r['id']).casefold()]
    for row in visible[:100]:
        label, actions = st.columns([3, 1], vertical_alignment='center')
        label.write(row['title'])
        label.caption(f"{row['area']} · v{row['version']}" + (' · Личный' if row.get('private') else ''))
        if actions.button('Открыть', key='library-' + doc_key(row)):
            st.query_params['source'] = row['ref']
            st.rerun()
        if row.get('private') and actions.button('Удалить личный файл', key='delete-' + row['id']):
            store.delete_private(username, row['id'])
            st.rerun()
    st.subheader('Загрузить для себя')
    personal_file = st.file_uploader('Личный файл доступен только вам', type=FILE_TYPES, key='personal')
    if st.button('Загрузить и обсудить', disabled=personal_file is None or demo):
        try:
            attach_private(personal_file)
            st.rerun()
        except (ValueError, PermissionError) as error:
            st.error(str(error))
    st.subheader('Предложить инструкцию')
    st.caption('PDF, DOCX, TXT, MD или JSON. Публикация происходит после проверки тимлидом.')
    upload = st.file_uploader('Файл инструкции', type=['pdf', 'docx', 'txt', 'md', 'json'], key='upload-' + username)
    with st.form('proposal'):
        title = st.text_input('Название', max_chars=180)
        ident = st.text_input('Идентификатор документа', 'new-instruction', max_chars=48)
        doc_area = st.text_input('Система (идентификатор)', area or 'реестр', max_chars=64)
        contact = st.text_input('Ответственный', 'Служба сопровождения учебной системы', max_chars=180)
        left, right = st.columns(2)
        version = left.number_input('Версия', min_value=1, max_value=100000, value=1)
        priority = right.number_input('Приоритет', min_value=1, max_value=100, value=30)
        roles = st.multiselect('Кому доступно', list(ROLES), default=[reader], format_func=ROLES.get)
        topic = st.text_input('Тема/операция', ident, max_chars=48, help='Одна тема обозначает одну операцию. Для JSON используются поля из файла.')
        proposed = st.form_submit_button('Отправить на проверку')
    if proposed:
        try:
            if upload is None:
                raise ValueError('Выберите файл')
            metadata = {'id': ident, 'rule': topic, 'topic': topic, 'version': int(version), 'priority': int(priority),
                        'title': title, 'contact': contact, 'roles': roles, 'area': doc_area}
            document = import_document(upload.name, upload.getvalue(), metadata)
            n = store.propose(document, profile, author=username, original=(Path(upload.name).name, upload.getvalue()))
            st.success(f'Предложение №{n} передано тимлиду. До утверждения ответы не меняются.')
        except (ValueError, TypeError, UnicodeError) as error:
            st.error(str(error))

if profile == 'lead':
    with tabs[2]:
        st.subheader('На подтверждении')
        reviews = store.reviews(profile)
        pending = [r for r in reviews if r['state'] == 'pending']
        if not pending:
            st.info('Новых предложений нет.')
        for review in pending:
            n, doc = review['n'], review['document']
            with st.expander(f"№{n}: {doc['title']}, версия {doc['version']}"):
                st.caption(f"Автор: {review['author']} · система: {doc['area']} · приоритет: {doc['priority']}")
                st.text('Права: ' + ', '.join(doc['roles']))
                related = [r for r in all_rows if r['area'] == doc['area'] and
                           (r['rule'] == doc['rule'] or r.get('topic') in {s.get('topic') for s in doc['sections']})]
                if related:
                    st.info('Проверьте согласованность с действующими источниками: ' + ', '.join(dict.fromkeys(r['ref'] for r in related)))
                for section in doc['sections']:
                    st.text(section['key'] + ' · ' + section['text'])
                    if section.get('facts'):
                        st.json(section['facts'])
                if st.button('Утвердить', key=f'approve-{n}'):
                    try:
                        store.approve(n, profile, reviewer=username)
                        st.rerun()
                    except ValueError as error:
                        st.error(str(error))
                reason = st.text_area('Причина отклонения', key=f'reason-{n}', max_chars=1000)
                if st.button('Отклонить', key=f'reject-{n}'):
                    try:
                        store.reject(n, profile, reason, reviewer=username)
                        st.rerun()
                    except ValueError as error:
                        st.error(str(error))
        with st.expander('История решений'):
            for review in reviews:
                if review['state'] != 'pending':
                    st.text(f"№{review['n']} · {review['document']['title']} · {review['state']}")
                    st.caption(f"Автор: {review['author']} · Проверил: {review['reviewer']}")
                    if review['comment']:
                        st.text(review['comment'])
