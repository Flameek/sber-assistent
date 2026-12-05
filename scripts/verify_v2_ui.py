"""Headless browser acceptance against a running, disposable authenticated stand."""
import os
from pathlib import Path
import sys

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.defense_check import files

URL = os.getenv('KB_DEMO_URL', 'http://127.0.0.1:8501')
PASSWORD = 'temporary-fixture-password'


def login(page, name, url=URL):
    page.goto(url)
    page.get_by_label('Логин').fill(name)
    page.get_by_label('Пароль').fill(PASSWORD)
    page.get_by_role('button', name='Войти', exact=True).click()
    expect(page.get_by_role('heading', name='Ассистент базы знаний ИБ')).to_be_visible()


def ask(page, question):
    page.get_by_role('tab', name='Помощник', exact=True).click()
    field = page.get_by_placeholder('Вопрос по базе знаний')
    field.fill(question)
    field.press('Enter')
    return page.get_by_test_id('stChatMessage').last


def verify(browser):
    author = browser.new_page(locale='ru-RU', accept_downloads=True)
    login(author, 'defense-owner')
    author.get_by_test_id('stSidebar').get_by_text('Поиск по инструкциям', exact=True).click()
    author.get_by_role('tab', name='Документы', exact=True).click()
    uploader = author.locator('input[type=file]').first
    filename = 'vega-register.docx'
    uploader.set_input_files({'name': filename, 'mimeType': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                              'buffer': files()[filename]})
    author.get_by_role('button', name='Загрузить и обсудить', exact=True).click()
    author.get_by_role('tab', name='Помощник', exact=True).click()
    expect(author.get_by_text('vega-register', exact=False).first).to_be_visible()
    reply = ask(author, 'Кто принимает окончательное решение по расхождению между журналом и руководством?')
    expect(reply).to_contain_text('архивариус')
    reply.get_by_test_id('stExpander').get_by_text('2. Резолюция', exact=False).first.click()
    reply.get_by_role('button', name='Открыть раздел инструкции', exact=True).click()
    expect(author.get_by_text('Открытый источник', exact=True)).to_be_visible()
    with author.expect_download() as downloaded:
        author.get_by_role('button', name='Скачать оригинал', exact=True).click()
    assert downloaded.value.suggested_filename == filename
    url = author.url
    assert 'source=' in url
    stranger = browser.new_page(locale='ru-RU')
    login(stranger, 'defense-stranger', url)
    expect(stranger.get_by_text('Раздел недоступен.', exact=True)).to_be_visible()
    expect(stranger.get_by_text('архивариус', exact=False)).to_have_count(0)
    print('PASS: Streamlit login, unknown DOCX upload, answer, original download, same-role denial', flush=True)


if __name__ == '__main__':
    with sync_playwright() as playwright, playwright.chromium.launch(channel='chrome') as browser:
        expect.set_options(timeout=15000)
        verify(browser)
