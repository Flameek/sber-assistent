import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.proto.Common_pb2 import FileURLs
from streamlit.proto.WidgetStates_pb2 import WidgetStates
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest
from kb.corpus import ROOT
from kb.store import Store
from kb.users import Users
from tests.test_workspace import EvidenceModel


class AppTests(unittest.TestCase):
    def test_question_source_and_role_switch_clear_history(self):
        fake = EvidenceModel()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, KB_BACKEND='local', KB_DEMO_MODE='true', KB_DB=str(Path(tmp)/'db')):
            with patch('kb.llm.ModelClient.complete', side_effect=fake.complete):
                app = AppTest.from_file(str(ROOT/'app.py')).run()
                self.assertFalse(app.exception)
                app.sidebar.selectbox[0].select('ib').run()
                app.chat_input[0].set_value('Как классифицировать инцидент по влиянию?').run()
                self.assertFalse(app.exception)
                self.assertTrue(any('УЧ-ИБ-7' in t.value or 'Категория' in t.value for t in app.text))
                next(b for b in app.button if b.label == 'Обсудить документ').click().run()
                self.assertIn('triage@1', app.multiselect[0].value)
                next(b for b in app.button if b.label == 'Открыть раздел инструкции').click().run()
                self.assertIn('triage@1#classify', app.query_params['source'])
                app.sidebar.selectbox[0].select('support').run()
                self.assertFalse(app.exception)
                self.assertFalse(any('УЧ-ИБ-7' in t.value for t in app.text))
                self.assertTrue(any('Раздел недоступен' in t.value for t in app.info))

    def test_chat_attachment_keeps_thread_and_scopes_next_question(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, KB_BACKEND='local', KB_DEMO_MODE='false', KB_DB=str(Path(tmp)/'db')):
            users = Users()
            users.create('attachment-owner', 'test-attachment-password', 'ib')
            app = AppTest.from_file(str(ROOT/'app.py'))
            app.session_state['auth_token'] = users.login('attachment-owner', 'test-attachment-password')
            app.run()
            next(r for r in app.sidebar.radio if r.label == 'Режим ответа').set_value('Поиск по инструкциям').run()
            def send(text, file=None):
                widget = app.chat_input[0]
                self.assertTrue(widget.proto.accept_file)
                state = WidgetStates()
                trigger = state.widgets.add(id=widget.id).chat_input_value
                trigger.data = text
                if file:
                    trigger.file_uploader_state.uploaded_file_info.add(file_id=file.file_id, name=file.name)
                with patch('streamlit.elements.widgets.chat._pop_upload_files',
                           side_effect=lambda value: [file] if value and value.uploaded_file_info else []):
                    app._run(state)

            send('Здравствуйте!')
            self.assertTrue(any(t.value == 'Здравствуйте!' for t in app.text))
            upload = UploadedFile(UploadedFileRec('fixture', 'taiga.txt', 'text/plain',
                                  'Папка модуля Тайга хранится в шкафу Клён. Её выдаёт дежурный техник.'.encode()), FileURLs())
            send('Где хранится папка модуля Тайга?', upload)
            self.assertFalse(app.exception)
            self.assertTrue(any(t.value == 'Здравствуйте!' for t in app.text))
            self.assertTrue(any('шкафу Клён' in t.value for t in app.text))
            self.assertTrue(app.multiselect[0].value[0].startswith('personal-'))
            self.assertEqual(len(Store().private('attachment-owner')), 1)
            send('А кто её выдаёт?')
            self.assertFalse(app.exception)
            self.assertTrue(any('дежурный техник' in t.value for t in app.chat_message[-1].text))

    def test_default_mode_requires_login(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, KB_BACKEND='local', KB_DEMO_MODE='false', KB_DB=str(Path(tmp)/'db')):
            app = AppTest.from_file(str(ROOT/'app.py')).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, 'Вход в базу знаний')
            self.assertEqual(len(app.chat_input), 0)
