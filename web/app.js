import { formatted } from './markdown.js';

const $ = (selector) => document.querySelector(selector);
const iconPaths = {
  shield: 'M12 22c5-2 8-5.8 8-11V5l-8-3-8 3v6c0 5.2 3 9 8 11Z M8.7 12l2.2 2.2 4.5-4.5',
  plus: 'M12 5v14M5 12h14', more: 'M5 12h.1m6.9 0h.1m6.9 0h.1', files: 'M8 3h7l4 4v14H5V3h3Zm7 0v5h4M8 12h8m-8 4h6',
  check: 'M5 12l4 4 10-10M4 20h16', users: 'M15 20v-2a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v2m13-6a4 4 0 0 1 5 4v2M12 7a3 3 0 1 1-6 0 3 3 0 0 1 6 0Zm4-3a3 3 0 0 1 0 6',
  settings: 'M4 7h16M4 17h16m-11-3v6m6-16v6', logout: 'M10 17v3H4V4h6v3m-1 5h12m-4-4 4 4-4 4',
  menu: 'M4 6h16M4 12h16M4 18h16', theme: 'M21 13a8.5 8.5 0 0 1-10-10A9 9 0 1 0 21 13Z',
  clip: 'M8 13l6-6a2 2 0 0 1 3 3l-7 7a4 4 0 0 1-6-6l8-8a5 5 0 0 1 7 7l-8 8',
  arrow: 'M12 19V5m-6 6 6-6 6 6', close: 'm6 6 12 12M6 18 18 6',
  copy: 'M8 8h12v12H8zM4 16V4h12', retry: 'M20 11a8 8 0 1 0-2 6m2-12v6h-6',
};

const state = {
  account: null, roles: {}, demo: false, threads: [], docs: new Map(),
  chat: null, panel: 'chat', busy: false, epoch: 0, noticeTimer: null,
};
const prompts = ['Помоги разобраться с рабочей инструкцией', 'Как сообщить о подозрительном письме?', 'Что можно спросить о документе?'];
const panelNames = { documents: 'Документы', reviews: 'Согласования', users: 'Пользователи', technical: 'Технический раздел' };

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function icon(node, name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.7');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', iconPaths[name]);
  svg.append(path);
  node.prepend(svg);
  return node;
}

function button(label, action, className = '', pictogram) {
  const node = el('button', label, className);
  node.type = 'button';
  if (pictogram) icon(node, pictogram);
  node.addEventListener('click', () => Promise.resolve().then(action).catch(handleError));
  return node;
}

function notify(message) {
  const node = $('#notice');
  node.textContent = message;
  node.hidden = false;
  clearTimeout(state.noticeTimer);
  state.noticeTimer = setTimeout(() => { node.hidden = true; }, 4800);
}

function handleError(error) {
  if (error.status === 401) {
    state.account = null;
    state.chat = null;
    state.docs.clear();
    $('#shell').hidden = true;
    $('#sign-in').hidden = false;
  }
  notify(error.message || 'Не удалось выполнить действие.');
}

async function request(path, { method = 'GET', data, form } = {}) {
  const headers = { 'X-KB-Client': 'web' };
  const init = { method, headers };
  if (form) init.body = form;
  else if (data !== undefined) {
    headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(data);
  }
  const response = await fetch('/api' + path, init);
  if (!response.ok) {
    let details;
    try { details = (await response.json()).detail; } catch { details = null; }
    const error = new Error(typeof details === 'string' ? details : 'Проверьте значения полей и попробуйте снова.');
    error.status = response.status;
    throw error;
  }
  if (response.status === 204) return null;
  const type = response.headers.get('content-type') || '';
  if (type.includes('ndjson')) return response;
  return type.includes('application/json') ? response.json() : null;
}

function currentURL(key, value) {
  const url = new URL(location.href);
  if (value) url.searchParams.set(key, value);
  else url.searchParams.delete(key);
  history.replaceState(null, '', url);
}

function navigation(open) {
  $('#sidebar').classList.toggle('open', open);
  $('#nav-scrim').hidden = !open;
  $('#toggle-nav').setAttribute('aria-expanded', String(open));
  $('#toggle-nav').setAttribute('aria-label', open ? 'Закрыть боковую панель' : 'Открыть боковую панель');
  if (open) $('#new-chat').focus();
}

async function refreshThreads() {
  state.threads = await request('/chats');
  renderThreads();
}

function renderThreads() {
  const nodes = state.threads.map(chat => {
    const item = button('', () => openChat(chat.id));
    item.append(el('span', chat.title));
    item.title = chat.title;
    if (state.panel === 'chat' && state.chat?.id === chat.id) item.setAttribute('aria-current', 'page');
    return item;
  });
  if (!nodes.length) nodes.push(el('p', 'Ваши диалоги появятся здесь.', 'muted empty-list'));
  $('#threads').replaceChildren(...nodes);
  $('#chat-options').hidden = !(state.chat && state.panel === 'chat');
}

async function refreshDocs(archives = true) {
  const docs = await request('/documents?archives=' + archives);
  for (const doc of docs) state.docs.set(doc.key, doc);
  return docs;
}

function visibility(panel) {
  state.panel = panel;
  $('#chat-view').hidden = panel !== 'chat';
  $('#management').hidden = panel === 'chat';
  $('#page-title').textContent = panelNames[panel] || state.chat?.title || 'Ассистент ИБ';
  for (const item of document.querySelectorAll('[data-panel]')) {
    if (item.dataset.panel === panel) item.setAttribute('aria-current', 'page');
    else item.removeAttribute('aria-current');
  }
  renderThreads();
  navigation(false);
}

async function openChat(id) {
  if (state.busy) return;
  state.chat = await request('/chats/' + id);
  $('#question').value = '';
  currentURL('chat', id);
  visibility('chat');
  renderChat();
}

function newChat() {
  if (state.busy) return;
  state.chat = null;
  $('#question').value = '';
  currentURL('chat', null);
  visibility('chat');
  renderChat();
  $('#question').focus();
}

async function ensureChat() {
  if (!state.chat) {
    state.chat = await request('/chats', { method: 'POST' });
    currentURL('chat', state.chat.id);
    await refreshThreads();
  }
  return state.chat;
}

function renderAttachments() {
  const container = $('#attachments');
  const selected = state.chat?.selected || [];
  container.hidden = !selected.length;
  container.replaceChildren(...selected.map(key => {
    const doc = state.docs.get(key);
    const chip = el('div', undefined, 'attachment');
    const label = el('span', doc?.title || key);
    label.title = label.textContent;
    const remove = button('', () => updateSelection(selected.filter(value => value !== key)), 'icon', 'close');
    remove.setAttribute('aria-label', 'Убрать из диалога: ' + label.textContent);
    remove.disabled = state.busy;
    chip.append(icon(el('span'), 'files'), label, remove);
    return chip;
  }));
}

async function updateSelection(selected) {
  if (state.busy) return;
  const chat = await ensureChat();
  state.chat = await request('/chats/' + chat.id, { method: 'PATCH', data: { rev: chat.rev, selected } });
  renderAttachments();
}

function copied(text) {
  return navigator.clipboard.writeText(text).then(() => notify('Ответ скопирован.'));
}

function renderAnswer(result, latest) {
  const wrapper = el('div', undefined, 'assistant');
  wrapper.append(el('p', 'Ассистент ИБ', 'byline'));
  const content = el('div', undefined, 'answer-content');
  const blocks = result.blocks?.length ? result.blocks : [{ text: result.text, verbatim: true }];
  for (const block of blocks) {
    const node = el('div');
    if (block.verbatim) node.append(el('pre', block.text));
    else formatted(node, block.text);
    content.append(node);
  }
  wrapper.append(content);
  if (result.sources?.length) {
    const citations = el('div', undefined, 'citations');
    citations.setAttribute('aria-label', 'Источники');
    result.sources.forEach((source, i) => {
      const label = `${i + 1}. ${source.title}${source.page ? ' · стр. ' + source.page : ''}`;
      const citation = button('', () => openSource(source.ref), 'citation');
      citation.append(el('span', label));
      citation.title = label;
      citations.append(citation);
    });
    wrapper.append(citations);
    for (const [i, block] of blocks.entries()) {
      if (blocks.length <= 1 || !block.refs?.length) continue;
      const links = el('div', undefined, 'citations');
      for (const ref of new Set(block.refs)) {
        const index = result.sources.findIndex(s => s.ref === ref);
        if (index >= 0) {
          const chip = button(String(index + 1), () => openSource(ref), 'citation');
          chip.setAttribute('aria-label', 'Источник ' + (index + 1) + ': ' + result.sources[index].title);
          links.append(chip);
        }
      }
      content.children[i].append(links);
    }
  }
  const actions = el('div', undefined, 'answer-actions');
  actions.append(button('Копировать', () => copied(result.text), '', 'copy'));
  if (latest) {
    const repeat = button('Повторить ответ', () => send(true), '', 'retry');
    repeat.disabled = state.busy;
    actions.append(repeat);
  }
  wrapper.append(actions);
  return wrapper;
}

function renderChat(pending = '') {
  const target = $('#conversation');
  const turns = state.chat?.messages || [];
  target.replaceChildren();
  if (!turns.length && !pending) {
    const welcome = el('div', undefined, 'welcome');
    const mark = icon(el('span', undefined, 'brand-mark'), 'shield');
    mark.setAttribute('aria-hidden', 'true');
    const examples = el('div', undefined, 'prompts');
    examples.append(...prompts.map(prompt => button(prompt, () => {
      $('#question').value = prompt;
      $('#question').focus();
    })));
    welcome.append(mark, el('h1', 'С чем помочь?'),
      el('p', 'Задайте вопрос о рабочей процедуре или прикрепите документы для обсуждения.', 'muted'), examples);
    target.append(welcome);
  }
  turns.forEach((turn, i) => {
    const section = el('article', undefined, 'turn');
    section.append(el('p', turn.question, 'question'), renderAnswer(turn.result, i === turns.length - 1 && !turn.unavailable));
    target.append(section);
  });
  if (pending) {
    const section = el('article', undefined, 'turn');
    section.append(el('p', pending, 'question'));
    target.append(section);
  }
  renderAttachments();
  const feed = $('#feed');
  feed.scrollTop = feed.scrollHeight;
}

function busy(value, label) {
  state.busy = value;
  $('#send').disabled = value;
  $('#attach').disabled = value;
  $('#chat-options').disabled = value;
  $('#new-chat').disabled = value;
  $('#composer').setAttribute('aria-busy', String(value));
  $('#compose-state').textContent = label;
  renderAttachments();
}

async function send(regenerate = false) {
  if (state.busy) return;
  const epoch = state.epoch;
  const textarea = $('#question');
  const question = textarea.value.trim();
  if (!regenerate && !question) { textarea.focus(); return; }
  busy(true, 'Готовлю запрос…');
  if (!regenerate) textarea.value = '';
  try {
    const chat = await ensureChat();
    if (!regenerate) renderChat(question);
    const response = await request('/chats/' + chat.id + '/turns', { method: 'POST',
      data: { question, rev: chat.rev, selected: chat.selected, regenerate } });
    const stream = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    let finished = false;
    for (;;) {
      const { done, value } = await stream.read();
      if (state.epoch !== epoch) { await stream.cancel(); return; }
      if (done) break;
      buffer += value;
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines.filter(Boolean)) {
        const update = JSON.parse(line);
        if (update.error) throw new Error(update.error);
        if (update.stage) $('#compose-state').textContent = update.stage;
        if (update.chat) { state.chat = update.chat; finished = true; }
      }
    }
    if (!finished) throw new Error('Соединение прервалось. Попробуйте ещё раз.');
    if (state.panel === 'chat') $('#page-title').textContent = state.chat.title;
    await refreshThreads();
  } catch (error) {
    if (state.epoch !== epoch) return;
    if (!regenerate && !textarea.value) textarea.value = question;
    handleError(error);
  } finally {
    if (state.epoch === epoch) {
      busy(false, '');
      renderChat();
      if (state.panel === 'chat' && !document.querySelector('dialog[open]')) textarea.focus();
    }
  }
}

async function uploadFiles(files, attachToChat) {
  if (!files.length || state.busy) return;
  const selected = attachToChat ? state.chat?.selected || [] : [];
  if (files.length + selected.length > 4) throw new Error('За раз можно прикрепить до четырёх документов.');
  if (files.some(file => !file.size || file.size > 5 * 1024 * 1024)) throw new Error('Размер файла должен быть от 1 байта до 5 МиБ.');
  const form = new FormData();
  files.forEach(file => form.append('files', file));
  busy(true, 'Загружаю документы…');
  try {
    const chat = attachToChat ? await ensureChat() : null;
    const uploaded = await request('/documents/private', { method: 'POST', form });
    uploaded.forEach(doc => state.docs.set(doc.key, doc));
    if (attachToChat) {
      state.chat = await request('/chats/' + chat.id, { method: 'PATCH',
        data: { rev: chat.rev, selected: [...selected, ...uploaded.map(doc => doc.key)] } });
      if (state.panel === 'chat') $('#page-title').textContent = state.chat.title;
    } else if (state.panel === 'documents') await showDocuments();
    notify(uploaded.length === 1 ? 'Документ добавлен.' : 'Документы добавлены.');
  } finally {
    busy(false, '');
    renderThreads();
    if (state.panel === 'chat') $('#question').focus();
  }
}

async function openSource(ref) {
  const dialog = $('#source-dialog');
  if (!dialog.open) dialog.showModal();
  $('#source-title').textContent = 'Источник';
  $('#source-location').textContent = '';
  $('#source-body').replaceChildren(el('p', 'Открываю источник…', 'muted'));
  currentURL('source', ref);
  try {
    const source = await request('/sources?ref=' + encodeURIComponent(ref));
    if (new URL(location.href).searchParams.get('source') !== ref) return;
    $('#source-title').textContent = source.title;
    $('#source-location').textContent = `Версия ${source.version}${source.page ? ' · страница ' + source.page : ''}`;
    const selector = el('select');
    for (const section of source.sections) selector.append(new Option(section.heading + (section.page ? ' · стр. ' + section.page : ''), section.ref));
    selector.value = ref;
    selector.addEventListener('change', () => openSource(selector.value));
    const label = el('label', 'Раздел');
    label.append(selector);
    const actions = el('div', undefined, 'dialog-actions');
    const download = el('a', 'Скачать документ', 'button outline');
    download.href = '/api/sources/download?ref=' + encodeURIComponent(ref);
    const use = button('Добавить в диалог', async () => {
      if (state.busy) return;
      const selected = state.chat?.selected || [];
      if (selected.includes(source.key)) { notify('Документ уже в диалоге.'); return; }
      if (selected.length >= 4) throw new Error('В чате можно выбрать до четырёх документов.');
      state.docs.set(source.key, source);
      await updateSelection([...selected, source.key]);
      dialog.close();
      visibility('chat');
      renderChat();
      $('#question').focus();
    }, 'outline');
    use.disabled = state.busy;
    actions.append(download, use);
    $('#source-body').replaceChildren(label, el('pre', source.text, 'source-text'),
      el('p', 'Ответственный: ' + source.contact, 'muted'), actions);
  } catch (error) {
    $('#source-body').replaceChildren(el('p', error.message, 'error'));
  }
}

function actionDialog(title, body) {
  $('#action-title').textContent = title;
  $('#action-body').replaceChildren(body);
  const dialog = $('#action-dialog');
  if (!dialog.open) dialog.showModal();
}

function confirmation(title, description, label, action) {
  const content = el('div');
  content.append(el('p', description), button(label, async () => {
    await action();
    $('#action-dialog').close();
  }, 'danger outline'));
  actionDialog(title, content);
}

function chatActions() {
  if (!state.chat || state.busy) return;
  const chat = state.chat;
  const form = el('form');
  const label = el('label', 'Название диалога');
  const input = el('input');
  input.required = true;
  input.maxLength = 80;
  input.value = chat.title;
  label.append(input);
  const save = el('button', 'Сохранить название', 'primary');
  save.type = 'submit';
  form.append(label, save);
  form.append(button('Удалить диалог', () => confirmation('Удалить диалог?',
    'Сообщения этого диалога будут удалены. Загруженные документы останутся в библиотеке.', 'Удалить диалог', async () => {
      await request('/chats/' + chat.id, { method: 'DELETE' });
      await refreshThreads();
      newChat();
      notify('Диалог удалён.');
    }), 'danger'));
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    try {
      state.chat = await request('/chats/' + chat.id, { method: 'PATCH', data: { rev: chat.rev, title: input.value } });
      visibility('chat');
      await refreshThreads();
      $('#action-dialog').close();
    } catch (error) { handleError(error); }
  });
  actionDialog('Действия с диалогом', form);
  input.focus();
  input.select();
}

function field(label, name, { type = 'text', value = '', required = true, pattern, choices } = {}) {
  const wrapper = el('label', label);
  const input = el(choices ? 'select' : 'input');
  input.name = name;
  input.required = required;
  if (choices) Object.entries(choices).forEach(([key, title]) => input.append(new Option(title, key)));
  else {
    input.type = type;
    if (type === 'file') input.accept = '.pdf,.docx,.txt,.md,.json';
    if (pattern) input.pattern = pattern;
  }
  if (value) input.value = value;
  wrapper.append(input);
  return wrapper;
}

function makeForm(fields, label, submit) {
  const form = el('form', undefined, 'form-grid');
  form.append(...fields);
  const save = el('button', label, 'primary');
  save.type = 'submit';
  form.append(save);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    save.disabled = true;
    try { await submit(new FormData(form)); } catch (error) { handleError(error); }
    finally { save.disabled = false; }
  });
  return form;
}

function propose() {
  const form = makeForm([
    field('Файл инструкции', 'file', {type:'file'}), field('Название', 'title', {required:false}),
    field('Идентификатор', 'identifier', {required:false}), field('Операция', 'rule', {required:false}),
    field('Система', 'area', {value:'реестр', required:false}), field('Ответственный', 'contact', {required:false}),
    field('Версия', 'version', {type:'number', value:'1'}), field('Приоритет', 'priority', {type:'number', value:'30'}),
    field('Минимальная роль для доступа', 'roles', {choices:state.roles, value:state.account.profile}),
  ], 'Отправить на проверку', async form => {
    await request('/proposals', { method:'POST', form });
    $('#action-dialog').close();
    notify('Инструкция отправлена тимлиду на проверку.');
  });
  const box = el('div');
  box.append(el('p', 'Для готового JSON используются данные файла. Для PDF, DOCX, TXT и MD заполните сведения об инструкции.', 'muted'), form);
  actionDialog('Предложить инструкцию', box);
}

async function showDocuments() {
  const content = el('div');
  content.append(el('h1','Документы'));
  const toolbar = el('div', undefined, 'toolbar');
  const search = el('input');
  search.type = 'search';
  search.placeholder = 'Поиск по названию';
  search.setAttribute('aria-label', 'Поиск по названию');
  const archive = el('label', undefined, 'switch');
  const check = el('input');
  check.type = 'checkbox';
  archive.append(check, el('span','Архивные версии'));
  const upload = el('input');
  upload.type = 'file';
  upload.multiple = true;
  upload.accept = '.pdf,.docx,.txt,.md,.json';
  upload.hidden = true;
  upload.addEventListener('change', () => uploadFiles([...upload.files], false).catch(handleError));
  toolbar.append(search, archive, button('Загрузить личные', () => upload.click(), 'outline'), upload,
    button('Предложить инструкцию', propose, 'outline'));
  const list = el('div');
  content.append(toolbar, list);
  $('#management').replaceChildren(content);
  let entries = await refreshDocs(false);
  function showList() {
    const query = search.value.toLocaleLowerCase().trim();
    const filtered = entries.filter(doc => `${doc.title} ${doc.key}`.toLocaleLowerCase().includes(query));
    list.replaceChildren(...filtered.map(doc => {
      const row = el('div', undefined, 'record');
      const info = el('div');
      info.append(el('h3', doc.title), el('small', `${doc.private ? 'Личный' : doc.area} · версия ${doc.version}`));
      const actions = el('div', undefined, 'actions');
      actions.append(button('Открыть', () => openSource(doc.ref), 'outline'));
      if (doc.private) actions.append(button('Удалить', () => confirmation('Удалить личный документ?',
        doc.title, 'Удалить документ', async () => {
          await request('/documents/private/' + encodeURIComponent(doc.key.split('@')[0]), {method:'DELETE'});
          state.docs.delete(doc.key);
          if (state.chat) state.chat = await request('/chats/' + state.chat.id);
          await showDocuments();
          notify('Документ удалён.');
        }), 'danger'));
      row.append(info, actions);
      return row;
    }));
    if (!filtered.length) list.append(el('p', 'Документы не найдены.', 'muted'));
  }
  showList();
  search.addEventListener('input', showList);
  check.addEventListener('change', async () => {
    try { entries = await refreshDocs(check.checked); showList(); } catch (error) { handleError(error); }
  });
}

async function showReviews() {
  const records = await request('/reviews');
  const panel = el('div');
  panel.append(el('h1','Согласования'));
  if (!records.length) panel.append(el('p','Предложений пока нет.', 'muted'));
  for (const review of records) {
    const doc = review.document;
    const detail = el('details');
    const status = {pending:'На проверке', approved:'Утверждено', rejected:'Отклонено'}[review.state];
    detail.append(el('summary', `${doc.title} · версия ${doc.version} · ${status}`),
      el('p', `Автор: ${review.author} · доступ: ${doc.roles.map(key => state.roles[key]).join(', ')} · приоритет: ${doc.priority}`, 'muted'));
    if (review.reviewer) detail.append(el('p', 'Проверил: ' + review.reviewer, 'muted'));
    if (review.comment) detail.append(el('p', review.comment));
    for (const section of doc.sections) {
      detail.append(el('h3', section.heading || section.key), el('pre', section.text, 'source-text'));
      if (section.facts) detail.append(el('pre', JSON.stringify(section.facts, null, 2), 'source-text'));
    }
    if (review.related.length) {
      const links = el('div', undefined, 'dialog-actions');
      links.append(el('span', 'Связанные инструкции'));
      review.related.forEach(doc => links.append(button(doc.title, () => openSource(doc.ref), 'outline')));
      detail.append(links);
    }
    if (review.state === 'pending') {
      const reason = el('textarea');
      reason.placeholder = 'Причина отклонения';
      reason.setAttribute('aria-label', 'Причина отклонения');
      reason.maxLength = 1000;
      const actions = el('div', undefined, 'dialog-actions');
      const decide = async approve => {
        await request('/reviews/' + review.n, { method:'POST', data:{ approve, comment:reason.value } });
        await showReviews();
        notify(approve ? 'Инструкция утверждена.' : 'Предложение отклонено.');
      };
      actions.append(button('Утвердить', () => decide(true), 'primary'), button('Отклонить', () => decide(false), 'danger outline'));
      detail.append(reason, actions);
    }
    panel.append(detail);
  }
  $('#management').replaceChildren(panel);
}

async function showUsers() {
  const users = await request('/users');
  const panel = el('div');
  panel.append(el('h1','Пользователи'));
  if (!state.demo) panel.append(button('Создать пользователя', () => {
    actionDialog('Новый пользователь', makeForm([
      field('Логин', 'username', {pattern:'[a-zA-Z0-9_.\\-]{3,48}'}),
      field('Начальный пароль', 'password', {type:'password'}),
      field('Роль', 'profile', {choices:state.roles}),
    ], 'Создать пользователя', async form => {
      await request('/users', { method:'POST', data:Object.fromEntries(form) });
      $('#action-dialog').close();
      await showUsers();
      notify('Пользователь создан.');
    }));
  }, 'outline'));
  for (const user of users) {
    const row = el('div', undefined, 'record');
    const info = el('div');
    info.append(el('h3',user.username), el('small',state.roles[user.profile]));
    row.append(info);
    if (!state.demo && user.username !== state.account.username) {
      row.append(button('Изменить роль', () => actionDialog('Роль пользователя ' + user.username,
        makeForm([field('Новая роль', 'profile', {choices:state.roles, value:user.profile})], 'Сохранить роль', async form => {
          await request('/users/' + encodeURIComponent(user.username), {method:'PATCH', data:Object.fromEntries(form)});
          $('#action-dialog').close();
          await showUsers();
          notify('Роль обновлена. Пользователю нужно войти заново.');
        })), 'outline'));
    }
    panel.append(row);
  }
  $('#management').replaceChildren(panel);
}

async function showTechnical() {
  const data = await request('/technical' + (state.chat ? '?identifier=' + encodeURIComponent(state.chat.id) : ''));
  const panel = el('div');
  panel.append(el('h1', 'Технический раздел'));
  const fields = [['Провайдер',data.provider],['Модель',data.model],['Протокол',data.local_api],
    ['Поисковый сервис',data.search],['Смысловой поиск',data.semantic === '0' ? 'Выключен' : 'Включён']];
  for (const [label, value] of fields) {
    const row = el('div', undefined, 'record');
    row.append(el('strong',label), el('span',value,'muted'));
    panel.append(row);
  }
  if (data.recent.length) {
    panel.append(el('h2','Последние ответы'));
    const table = el('table');
    const head = table.createTHead().insertRow();
    for (const title of ['Действие','Результат','Вызовы модели','Время, мс','Этапы']) head.append(el('th',title));
    const stages = {understanding:'Намерение',context:'Контекст',search:'Поиск',generation:'Генерация',verification:'Проверка'};
    const statuses = {ok:'готово',empty:'пустой результат',skipped:'пропущен',error:'ошибка',blocked:'заблокировано',
      unavailable:'недоступно',unavailable_attachment:'вложение недоступно',local_model_required:'нужна локальная модель'};
    const reasons = {irrelevant:'мимо вопроса',unsupported:'источник не подтверждает',wrong_context:'не учтены условия',
      misclassified:'неверный тип абзаца',unsafe:'проверка безопасности',redundant:'повтор',missing_verdict:'нет вердикта',
      invalid_block:'неверная структура или ссылка',invalid_literal:'расхождение с источником',
      invalid_proof:'подтверждающий фрагмент не совпал с источником'};
    for (const item of data.recent) {
      const row = table.insertRow();
      for (const value of [item.action || '—',item.delivery,item.attempts,item.ms]) row.append(el('td',String(value)));
      const cell = row.insertCell();
      for (const [stage, name] of Object.entries(stages)) {
        const step = item.stages?.[stage];
        if (!step) continue;
        const details = [statuses[step.status], step.ms == null ? '' : `${step.ms} мс`,
          step.turns == null ? '' : `ходов: ${step.turns}, пропущено: ${step.omitted}`,
          step.passages == null ? '' : `поисков: ${step.lookups}, фрагментов: ${step.passages}`,
          step.accepted == null ? '' : `принято: ${step.accepted}, отклонено: ${step.rejected}, пробелов: ${step.uncovered}`,
          ...Object.entries(step.reasons || {}).map(([reason, count]) => `${reasons[reason] || reason}: ${count}`),
          step.errors ? `ошибок: ${step.errors}` : ''].filter(Boolean).join(' · ');
        cell.append(el('div', `${name} — ${details}`));
      }
    }
    const scroll = el('div', undefined, 'table-scroll');
    scroll.append(table);
    panel.append(scroll);
  }
  $('#management').replaceChildren(panel);
}

async function showPanel(panel) {
  visibility(panel);
  if (panel === 'chat') { renderChat(); return; }
  $('#management').replaceChildren(el('p','Загрузка…','muted'));
  await {documents:showDocuments,reviews:showReviews,users:showUsers,technical:showTechnical}[panel]();
}

function selectedTheme() {
  const theme = document.documentElement.dataset.theme;
  return theme === 'dark' || theme === 'system' && matchMedia('(prefers-color-scheme: dark)').matches;
}

function applyTheme(mode) {
  document.documentElement.dataset.theme = mode;
  $('#theme').setAttribute('aria-label', selectedTheme() ? 'Включить светлую тему' : 'Включить тёмную тему');
}

async function bootstrap() {
  const session = await request('/session');
  Object.assign(state, session);
  if (!state.account) {
    $('#shell').hidden = true;
    $('#sign-in').hidden = false;
    $('#demo-login').hidden = !state.demo;
    $('#login').hidden = state.demo;
    $('#demo-login select').replaceChildren(...Object.entries(state.roles).map(([key,title]) => new Option(title,key)));
    return;
  }
  $('#sign-in').hidden = true;
  $('#shell').hidden = false;
  $('#account-name').textContent = state.account.username;
  $('#account-role').textContent = state.roles[state.account.profile];
  document.querySelectorAll('[data-lead]').forEach(node => { node.hidden = state.account.profile !== 'lead'; });
  await Promise.all([refreshThreads(), refreshDocs()]);
  const url = new URL(location.href);
  const id = url.searchParams.get('chat');
  if (id && state.threads.some(chat => chat.id === id)) await openChat(id);
  else newChat();
  if (url.searchParams.has('source')) await openSource(url.searchParams.get('source'));
}

document.querySelectorAll('[data-icon]').forEach(node => icon(node, node.dataset.icon));
document.querySelectorAll('[data-close]').forEach(node => node.addEventListener('click', () => $('#' + node.dataset.close).close()));
document.querySelectorAll('[data-panel]').forEach(node => node.addEventListener('click', () => showPanel(node.dataset.panel).catch(handleError)));
$('#source-dialog').addEventListener('close', () => currentURL('source', null));
$('#toggle-nav').addEventListener('click', () => navigation(!$('#sidebar').classList.contains('open')));
$('#nav-scrim').addEventListener('click', () => { navigation(false); $('#toggle-nav').focus(); });
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && $('#sidebar').classList.contains('open') && !document.querySelector('dialog[open]')) {
    navigation(false);
    $('#toggle-nav').focus();
  }
});
$('#new-chat').addEventListener('click', newChat);
$('#chat-options').addEventListener('click', chatActions);
$('#composer').addEventListener('submit', event => { event.preventDefault(); send(); });
$('#question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && !matchMedia('(pointer: coarse)').matches) {
    event.preventDefault();
    send();
  }
});
$('#attach').addEventListener('click', () => $('#chat-files').click());
$('#chat-files').addEventListener('change', event => {
  const files = [...event.target.files];
  event.target.value = '';
  uploadFiles(files, true).catch(handleError);
});
$('#logout').addEventListener('click', async () => {
  try {
    await request('/logout', {method:'POST'});
    state.epoch++;
    busy(false, '');
    state.docs.clear(); state.chat = null; state.threads = []; state.busy = false;
    currentURL('chat', null);
    currentURL('source', null);
    await bootstrap();
  } catch (error) { handleError(error); }
});
for (const form of [$('#login'), $('#demo-login')]) form.addEventListener('submit', async event => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  $('#login-error').textContent = '';
  const submit = form.querySelector('button');
  submit.disabled = true;
  try {
    await request(form.id === 'login' ? '/login' : '/demo/' + encodeURIComponent(data.profile),
      {method:'POST', data: form.id === 'login' ? data : undefined});
    form.reset();
    await bootstrap();
  } catch (error) { $('#login-error').textContent = error.message; }
  finally { submit.disabled = false; }
});
applyTheme(localStorage.getItem('kb-theme') || 'system');
$('#theme').addEventListener('click', () => {
  const mode = selectedTheme() ? 'light' : 'dark';
  localStorage.setItem('kb-theme',mode);
  applyTheme(mode);
});
bootstrap().catch(handleError);
