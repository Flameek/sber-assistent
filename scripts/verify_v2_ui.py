"""Headless browser acceptance against a running, disposable authenticated stand."""
import argparse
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
    field = page.get_by_placeholder('Вопрос по базе знаний')
    field.fill(question)
    field.press('Enter')
    return page.get_by_test_id('stChatMessage').last


def verify(browser, *, ai=False, mobile=False):
    viewport = {'width': 390, 'height': 850} if mobile else {'width': 1280, 'height': 900}
    author = browser.new_page(locale='ru-RU', accept_downloads=True, viewport=viewport)
    login(author, 'defense-owner')
    sidebar = author.get_by_test_id('stSidebar')
    expand_sidebar = author.get_by_test_id('stExpandSidebarButton')
    collapse_sidebar = sidebar.get_by_test_id('stSidebarCollapseButton').get_by_role('button')
    if not ai:
        if mobile and expand_sidebar.is_visible():
            expand_sidebar.click()
        sidebar.get_by_text('Поиск по инструкциям', exact=True).click()
    if mobile and collapse_sidebar.is_visible():
        collapse_sidebar.click()
    greeting = 'Добрый вечер, чем можешь помочь?'
    expect(ask(author, greeting)).to_contain_text('найти рабочую инструкцию')
    expect(ask(author, 'Как подключиться к корпоративному VPN?')).to_contain_text('Банк-Лаб VPN')
    expect(ask(author, 'А какой профиль там выбрать?')).to_contain_text('Учебный контур')

    filename = 'vega-register.docx'
    data = files()[filename]
    attach = author.get_by_test_id('stChatInputFileUploadButton')
    expect(attach).to_be_visible()
    with author.expect_file_chooser() as picker:
        attach.click()
    picker.value.set_files({'name': filename, 'mimeType': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                            'buffer': data})
    expect(author.get_by_test_id('stChatInputFileName')).to_contain_text(filename)
    reply = ask(author, 'Кто принимает окончательное решение по расхождению между журналом и руководством?')
    expect(reply).to_contain_text('архивариус')
    expect(author.get_by_text(greeting, exact=True).first).to_be_visible()
    expect(author.get_by_text('Файл «vega-register.docx» добавлен в диалог.', exact=True)).to_be_visible()
    expect(ask(author, 'А какой срок указан для терминала?')).to_contain_text('4 часа')

    reply = ask(author, 'Кто принимает окончательное решение по расхождению между журналом и руководством?')
    section = reply.get_by_test_id('stExpander').filter(has_text='2. Резолюция')
    section.locator('summary').click()
    section.get_by_role('button', name='Открыть раздел инструкции', exact=True).click()
    expect(author.get_by_text('Открытый источник', exact=True)).to_be_visible()
    with author.expect_download() as downloaded:
        author.get_by_role('button', name='Скачать оригинал', exact=True).click()
    assert downloaded.value.suggested_filename == filename
    assert downloaded.value.path().read_bytes() == data

    url = author.url
    assert 'source=' in url
    stranger = browser.new_page(locale='ru-RU')
    login(stranger, 'defense-stranger', url)
    expect(stranger.get_by_text('Раздел недоступен.', exact=True)).to_be_visible()
    expect(stranger.get_by_text('архивариус', exact=False)).to_have_count(0)
    if mobile and expand_sidebar.is_visible():
        expand_sidebar.click()
    sidebar.get_by_role('button', name='Новый диалог', exact=True).click()
    if mobile and collapse_sidebar.is_visible():
        collapse_sidebar.click()
    expect(author.get_by_text(greeting, exact=True)).to_have_count(0)
    expect(ask(author, 'А какой профиль там выбрать?')).to_contain_text('имеете в виду')
    print(f'PASS: login, chat intent, follow-up, file picker, private upload, thread, download, ACL ({viewport["width"]}px)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ai', action='store_true', help='Keep the application in AI mode')
    parser.add_argument('--mobile', action='store_true', help='Run at a narrow viewport')
    args = parser.parse_args()
    executable = os.getenv('KB_CHROMIUM_EXECUTABLE')
    launch = {'executable_path': executable} if executable else {'channel': 'chrome'}
    with sync_playwright() as playwright, playwright.chromium.launch(**launch) as browser:
        expect.set_options(timeout=30000 if args.ai else 15000)
        verify(browser, ai=args.ai, mobile=args.mobile)
