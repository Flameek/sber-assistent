import os, unittest
from kb.backend import Elastic,Local
from kb.corpus import chunks,seed,ROOT
from kb.service import Service
import json

@unittest.skipUnless(os.getenv("KB_TEST_ES")=="1","Запустите Elasticsearch и задайте KB_TEST_ES=1")
class ElasticIntegration(unittest.TestCase):
    def test_rag_publication_uses_new_index_and_preserves_access(self):
        from pathlib import Path
        import tempfile
        from kb.store import Store
        from kb.rag import Assistant
        from tests.test_rag import FakeModel
        with tempfile.TemporaryDirectory() as directory:
            store=Store(Path(directory)/'test.sqlite')
            model=FakeModel()
            assistant=Assistant(store,Elastic(),model)
            before=assistant.ask('ib','Как получить доступ к реестру?')
            self.assertEqual(before['sources'][0]['ref'],'access@2#request')
            doc=json.loads((ROOT/'data/update-example.json').read_text(encoding="utf-8"))
            store.approve(store.propose(doc,'ib'),'lead')
            after=assistant.ask('ib','Как получить доступ к реестру?')
            self.assertEqual(after['sources'][0]['ref'],'access@3#request')
            self.assertIn('КУРС-03',after['text'])
            self.assertIsNone(assistant.source('ib','реестр','access@2#request'))
            self.assertIsNone(assistant.source('support','реестр','triage@1#classify'))

    def test_elastic_and_reference_agree_and_do_not_leak(self):
        rows=chunks(seed());a=Service(rows,Elastic());b=Service(rows,Local())
        for q in json.loads((ROOT/"data/questions.json").read_text(encoding="utf-8")):
            with self.subTest(case=q["id"]):
                self.assertEqual(a.ask(q['role'],q['question']),b.ask(q['role'],q['question']))
        self.assertIsNone(a.source("support","triage@1#classify"))
        self.assertIsNotNone(a.source("ib","triage@1#classify"))

    def test_workspace_uses_global_index_without_indexing_personal_files(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from kb.store import Store
        from kb.workspace import Workspace
        from kb.importer import import_document

        with TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / 'defense.sqlite', extended=True)
            engine = Elastic()
            workspace = Workspace(store, engine, search_only=True)
            metadata = {'id': 'private', 'rule': 'private', 'title': 'Кварцевый эталон',
                        'version': 1, 'priority': 40, 'area': 'defense', 'roles': ['ib'], 'contact': 'Автор'}
            raw = 'Кварцевый эталон хранится в ящике Сапфир.'.encode()
            doc = import_document('quartz.txt', raw, metadata)
            private = store.upload_private('alice', 'ib', doc, 'quartz.txt', raw)
            before = workspace.ask('ib', 'Как сообщить о подозрительном письме?', owner='alice')
            self.assertIn('phish-report', {s['id'] for s in before['sources']})
            self.assertIn(private, {r['id'] for r in workspace.active('ib', 'alice')})
            self.assertNotIn(private, {r['id'] for r in workspace.active('ib', 'bob')})
            indexed = engine.candidates(chunks(store.published()), 'lead', None)
            self.assertNotIn(private, {r['id'] for r in indexed})
            self.assertIsNone(workspace.read('support', 'alice', 'triage@1#classify'))
