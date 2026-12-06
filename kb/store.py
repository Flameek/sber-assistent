"""Durable documents and review decisions. Profiles are demo actors, not authentication."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from .corpus import ROOT, ROLES, chunks, seed, with_seniors
from .topics import TOPICS


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def validate(doc):
    if not isinstance(doc, dict):
        raise ValueError('Ожидается один JSON-объект')

    def word(value):
        return isinstance(value, str) and re.fullmatch(r'[a-z0-9_-]{1,48}', value)

    if not word(doc.get('id')) or not word(doc.get('rule')):
        raise ValueError('Некорректные id или rule')
    if type(doc.get('version')) is not int or not 1 <= doc['version'] <= 100000:
        raise ValueError('Неверная версия')
    if type(doc.get('priority')) is not int or not 1 <= doc['priority'] <= 100:
        raise ValueError('Приоритет должен быть от 1 до 100')
    roles = doc.get('roles')
    if not isinstance(roles, list) or not roles or any(not isinstance(r, str) or r not in ROLES for r in roles):
        raise ValueError('Неизвестная роль')
    for field in ('title', 'contact'):
        if not isinstance(doc.get(field), str) or not 1 <= len(doc[field].strip()) <= 180:
            raise ValueError('Проверьте поле ' + field)
    if not isinstance(doc.get('area'), str) or not re.fullmatch(r'[a-zа-яё0-9_-]{1,64}', doc['area']):
        raise ValueError('Область: до 64 строчных букв, цифр, дефисов или подчёркиваний')
    sections = doc.get('sections')
    if not isinstance(sections, list) or not 1 <= len(sections) <= 30:
        raise ValueError('Нужно от 1 до 30 разделов')
    cleaned = []
    seen = set()
    for section in sections:
        if not isinstance(section, dict):
            raise ValueError('Раздел должен быть объектом')
        if set(section) - {'key', 'text', 'topic', 'facts', 'page', 'heading'}:
            raise ValueError('Недопустимые поля раздела. Права задаются на уровне документа')
        if not word(section.get('key')) or section['key'] in seen:
            raise ValueError('Проверьте ключ раздела')
        if not isinstance(section.get('text'), str) or not 1 <= len(section['text'].strip()) <= 5000:
            raise ValueError('Проверьте текст раздела')
        seen.add(section['key'])
        item = {'key': section['key'], 'text': section['text']}
        if 'page' in section:
            if type(section['page']) is not int or not 1 <= section['page'] <= 100:
                raise ValueError('Некорректный номер страницы')
            item['page'] = section['page']
        if 'heading' in section:
            if not isinstance(section['heading'], str) or not 1 <= len(section['heading']) <= 180:
                raise ValueError('Некорректный заголовок раздела')
            item['heading'] = section['heading']
        if 'topic' in section:
            if not word(section['topic']):
                raise ValueError('Некорректный идентификатор темы раздела')
            item['topic'] = section['topic']
        if 'facts' in section:
            facts = section['facts']
            if not isinstance(facts, dict) or len(facts) > 20 or any(
                not word(k) or not isinstance(v, str) or not 1 <= len(v.strip()) <= 180
                for k, v in facts.items()
            ):
                raise ValueError('facts: до 20 коротких пар ключ — строковое значение')
            item['facts'] = facts
        cleaned.append(item)
    result = {k: doc[k] for k in ('id', 'rule', 'version', 'priority', 'title', 'contact', 'roles', 'area')}
    result['sections'] = cleaned
    return result


class Store:
    def __init__(self, path=None, *, extended=False):
        self.path = Path(path or os.getenv('KB_DB', '.local/handbook.sqlite'))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS docs (id TEXT, v INTEGER, body TEXT NOT NULL, PRIMARY KEY(id,v))')
            db.execute('CREATE TABLE IF NOT EXISTS proposals (n INTEGER PRIMARY KEY, body TEXT NOT NULL, state TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS originals (id TEXT, v INTEGER, name TEXT, data BLOB, PRIMARY KEY(id,v))')
            db.execute('CREATE TABLE IF NOT EXISTS proposed_files (n INTEGER PRIMARY KEY, name TEXT, data BLOB)')
            db.execute('CREATE TABLE IF NOT EXISTS private_docs (id TEXT PRIMARY KEY, owner TEXT, body TEXT, name TEXT, data BLOB)')
            db.execute('CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, owner TEXT, scope TEXT, body TEXT)')
            # Additive migration preserves existing documents, proposals and decisions.
            columns = {r[1] for r in db.execute('PRAGMA table_info(proposals)')}
            for column in ('author', 'reviewer', 'comment', 'created_at', 'resolved_at'):
                if column not in columns:
                    db.execute(f"ALTER TABLE proposals ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
            if not db.execute('SELECT 1 FROM docs LIMIT 1').fetchone():
                for raw in seed():
                    doc = validate(raw)
                    db.execute('INSERT OR IGNORE INTO docs VALUES (?,?,?)',
                               (doc['id'], doc['version'], json.dumps(doc, ensure_ascii=False)))
            if extended:
                db.execute('CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY)')
                flag = db.execute("INSERT OR IGNORE INTO migrations VALUES ('synthetic-library-v1')")
                if flag.rowcount:
                    existing = {row[0] for row in db.execute('SELECT DISTINCT id FROM docs')}
                    library = ROOT / 'data/library.json'
                    for entry in json.loads(library.read_text(encoding='utf-8')):
                        if entry['id'] in existing:
                            continue
                        doc = validate(entry)
                        db.execute('INSERT INTO docs VALUES (?,?,?)', (doc['id'], doc['version'], json.dumps(doc, ensure_ascii=False)))
                        original = ROOT / 'data/library' / Path(entry['filename']).name
                        if original.is_file():
                            db.execute('INSERT INTO originals VALUES (?,?,?,?)',
                                       (doc['id'], doc['version'], original.name, original.read_bytes()))

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def published(self):
        with self.db() as db:
            return [json.loads(r[0]) for r in db.execute('SELECT body FROM docs ORDER BY id,v')]

    def propose(self, doc, actor, author=None, original=None):
        if actor not in (*ROLES, 'lead'):
            raise PermissionError('Неизвестный профиль')
        doc = validate(doc)
        with self.db() as db:
            proposal = db.execute("INSERT INTO proposals(body,state,author,created_at) VALUES (?,'pending',?,?)",
                              (json.dumps(doc, ensure_ascii=False), author or actor, now())).lastrowid
            if original:
                db.execute("INSERT INTO proposed_files VALUES (?,?,?)", (proposal, *original))
            return proposal

    def pending(self, actor):
        return [(r['n'], r['document']) for r in self.reviews(actor) if r['state'] == 'pending']

    def reviews(self, actor):
        if actor != 'lead':
            raise PermissionError('Только тимлид')
        with self.db() as db:
            db.row_factory = sqlite3.Row
            records = [dict(r) for r in db.execute('SELECT * FROM proposals ORDER BY n DESC')]
        for record in records:
            record['document'] = json.loads(record.pop('body'))
        return records

    def approve(self, n, actor, reviewer=None):
        if actor != 'lead':
            raise PermissionError('Только тимлид')
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT body FROM proposals WHERE n=? AND state='pending'", (n,)).fetchone()
            if not row:
                raise ValueError('Предложение уже обработано или отсутствует')
            doc = validate(json.loads(row[0]))
            old = db.execute('SELECT MAX(v) FROM docs WHERE id=?', (doc['id'],)).fetchone()[0]
            if old is not None and doc['version'] <= old:
                raise ValueError('Версия должна быть новее опубликованной')
            current = [json.loads(r[0]) for r in db.execute('SELECT body FROM docs')]
            if len(chunks([*current, doc])) > 1000:
                raise ValueError('Лимит учебной базы — 1000 действующих разделов. Документ не опубликован.')
            db.execute('INSERT INTO docs VALUES (?,?,?)', (doc['id'], doc['version'], json.dumps(doc, ensure_ascii=False)))
            db.execute('INSERT INTO originals SELECT ?, ?, name, data FROM proposed_files WHERE n=?',
                       (doc['id'], doc['version'], n))
            db.execute('DELETE FROM proposed_files WHERE n=?', (n,))
            db.execute("UPDATE proposals SET state='approved',reviewer=?,resolved_at=? WHERE n=?",
                       (reviewer or actor, now(), n))

    def reject(self, n, actor, comment, reviewer=None):
        if actor != 'lead':
            raise PermissionError('Только тимлид')
        if not isinstance(comment, str) or not 1 <= len(comment.strip()) <= 1000:
            raise ValueError('Укажите причину отклонения, до 1000 символов')
        with self.db() as db:
            cursor = db.execute("UPDATE proposals SET state='rejected',reviewer=?,comment=?,resolved_at=? WHERE n=? AND state='pending'",
                                (reviewer or actor, comment.strip(), now(), n))
            if cursor.rowcount != 1:
                raise ValueError('Предложение уже обработано или отсутствует')
            db.execute('DELETE FROM proposed_files WHERE n=?', (n,))

    def upload_private(self, owner, role, doc, filename, content):
        return self.upload_private_batch(owner, role, [(doc, filename, content)])[0]

    def upload_private_batch(self, owner, role, files):
        if not owner or role not in ROLES:
            raise PermissionError('Войдите в свою учётную запись')
        if not 1 <= len(files) <= 4 or any(not 0 < len(content) <= 5 * 1024 * 1024 for _, _, content in files):
            raise ValueError('Можно загрузить до четырёх файлов размером не более 5 МиБ каждый')
        items = []
        for doc, filename, content in files:
            identifier = 'personal-' + uuid4().hex
            clean = validate({**doc, 'id': identifier, 'roles': [role], 'version': 1})
            items.append((identifier, owner, json.dumps(clean, ensure_ascii=False), Path(filename).name, content))
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            count = db.execute('SELECT COUNT(*) FROM private_docs WHERE owner=?', (owner,)).fetchone()[0]
            if count + len(items) > 10:
                raise ValueError('Можно хранить до десяти личных документов')
            db.executemany('INSERT INTO private_docs VALUES (?,?,?,?,?)', items)
        return [item[0] for item in items]

    def private(self, owner):
        if not owner:
            return []
        with self.db() as db:
            return [json.loads(row[0]) for row in db.execute('SELECT body FROM private_docs WHERE owner=?', (owner,))]

    def delete_private(self, owner, identifier):
        with self.db() as db:
            db.execute('DELETE FROM private_docs WHERE owner=? AND id=?', (owner, identifier))

    def original(self, role, owner, row):
        # Recheck both ACLs in the same consistent database snapshot as the bytes.
        with self.db() as db:
            db.execute('BEGIN')
            if row.get('private'):
                value = db.execute('SELECT body,name,data FROM private_docs WHERE owner=? AND id=?',
                                   (owner, row['id'])).fetchone()
                return (value[1], value[2]) if value and role in with_seniors(json.loads(value[0])['roles']) else None
            current = db.execute('SELECT body FROM docs WHERE id=? ORDER BY v DESC LIMIT 1', (row['id'],)).fetchone()
            if not current or role not in with_seniors(json.loads(current[0])['roles']):
                return None
            target = db.execute('SELECT body,name,data FROM docs JOIN originals USING (id,v) WHERE id=? AND v=?',
                                (row['id'], row['version'])).fetchone()
            return (target[1], target[2]) if target and role in with_seniors(json.loads(target[0])['roles']) else None

    def conversations(self, owner, scope):
        with self.db() as db:
            return [(row[0], json.loads(row[1])) for row in db.execute(
                'SELECT id,body FROM conversations WHERE owner=? AND scope=? ORDER BY rowid DESC LIMIT 25', (owner, scope))]

    def advance_conversations(self, owner, role, before, after):
        """Keep existing threads when the only change was adding a private document."""
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            for identifier, scope in db.execute('SELECT id,scope FROM conversations WHERE owner=?', (owner,)).fetchall():
                try:
                    parts = json.loads(scope)
                except ValueError:
                    continue
                if isinstance(parts, list) and len(parts) == 6 and parts[0] == role and parts[3] == before:
                    parts[3] = after
                    db.execute('UPDATE conversations SET scope=? WHERE id=? AND owner=?',
                               (json.dumps(parts, ensure_ascii=False), identifier, owner))

    def save_conversation(self, owner, scope, identifier, data):
        with self.db() as db:
            db.execute('INSERT INTO conversations VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body '
                       'WHERE owner=excluded.owner AND scope=excluded.scope',
                       (identifier, owner, scope, json.dumps(data, ensure_ascii=False)))
            db.execute('DELETE FROM conversations WHERE owner=? AND id NOT IN '
                       '(SELECT id FROM conversations WHERE owner=? ORDER BY rowid DESC LIMIT 25)', (owner, owner))


    def chat_list(self, owner, role):
        with self.db() as db:
            rows = db.execute(
                """SELECT id,body FROM conversations WHERE owner=? AND scope=?
                   ORDER BY json_extract(body, '$.updated_at') DESC, rowid DESC LIMIT 100""",
                (owner, 'chat:' + role)).fetchall()
        return [(identifier, json.loads(body)) for identifier, body in rows]

    def migrate_chats(self, owner, role, revision):
        """Import legacy chats only from the user's current, authorized snapshot."""
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            for identifier, scope, raw in db.execute(
                    "SELECT id,scope,body FROM conversations WHERE owner=? AND scope LIKE '[%'", (owner,)).fetchall():
                try:
                    parts, body = json.loads(scope), json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(parts, list) or len(parts) != 6 or parts[0] != role or parts[3] != revision:
                    continue
                messages = body.get('messages', [])
                data = {'title': (messages[0]['question'][:80] if messages else 'Новый диалог'),
                        'updated_at': now(), 'messages': messages, 'selected': body.get('selected', []), 'rev': 0}
                db.execute('UPDATE conversations SET scope=?,body=? WHERE id=? AND owner=?',
                           ('chat:' + role, json.dumps(data, ensure_ascii=False), identifier, owner))

    def chat_read(self, owner, role, identifier):
        with self.db() as db:
            row = db.execute('SELECT body FROM conversations WHERE id=? AND owner=? AND scope=?',
                             (identifier, owner, 'chat:' + role)).fetchone()
        return json.loads(row[0]) if row else None

    def chat_create(self, owner, role):
        identifier = uuid4().hex
        body = {'title': 'Новый диалог', 'updated_at': now(), 'messages': [], 'selected': [], 'rev': 0}
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            count = db.execute('SELECT COUNT(*) FROM conversations WHERE owner=? AND scope=?',
                               (owner, 'chat:' + role)).fetchone()[0]
            if count >= 100:
                raise ValueError('Достигнут лимит в 100 диалогов. Удалите один из старых диалогов.')
            db.execute('INSERT INTO conversations VALUES (?,?,?,?)',
                       (identifier, owner, 'chat:' + role, json.dumps(body, ensure_ascii=False)))
        return identifier, body

    def chat_update(self, owner, role, identifier, expected, changes):
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            key = (identifier, owner, 'chat:' + role)
            row = db.execute('SELECT body FROM conversations WHERE id=? AND owner=? AND scope=?', key).fetchone()
            if not row:
                return None
            body = json.loads(row[0])
            if body['rev'] != expected:
                return None
            body.update(changes, updated_at=now(), rev=expected + 1)
            db.execute('UPDATE conversations SET body=? WHERE id=? AND owner=? AND scope=?',
                       (json.dumps(body, ensure_ascii=False), *key))
        return body

    def chat_delete(self, owner, role, identifier):
        with self.db() as db:
            return db.execute('DELETE FROM conversations WHERE id=? AND owner=? AND scope=?',
                              (identifier, owner, 'chat:' + role)).rowcount == 1
