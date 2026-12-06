"""Desktop/mobile browser acceptance of the authenticated web application."""
import argparse
import os
from pathlib import Path
import re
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
    expect(page.get_by_role('textbox', name='Сообщение ассистенту')).to_be_visible()


def ask(page, question):
    previous = page.locator('.assistant').count()
    page.get_by_role('textbox', name='Сообщение ассистенту').fill(question)
    page.get_by_role('button', name='Отправить', exact=True).click()
    expect(page.locator('.assistant')).to_have_count(previous + 1)
    return page.locator('.assistant').last


def verify(browser, *, ai=False, mobile=False, screenshot=None):
    viewport = {'width': 390, 'height': 850} if mobile else {'width': 1360, 'height': 900}
    author = browser.new_page(locale='ru-RU', accept_downloads=True, viewport=viewport)
    errors = []
    author.on('pageerror', lambda error: errors.append(str(error)))
    login(author, 'defense-owner')
    sidebar = author.get_by_role('complementary', name='Навигация')
    nav_button = author.get_by_role('button', name='Открыть боковую панель')
    if mobile:
        nav_button.click()
    sidebar.get_by_role('button', name='Новый диалог', exact=True).click()
    assert author.locator('body').evaluate('(node) => node.scrollWidth') <= viewport['width']
    expect(author.get_by_text('Режим ответа', exact=True)).to_have_count(0)
    if screenshot:
        author.screenshot(path=str(screenshot / ('mobile.png' if mobile else 'desktop.png')))

    greeting = 'Добрый вечер!'
    expect(ask(author, greeting)).to_be_visible()
    vpn_reply = ask(author, 'Как подключиться к корпоративному VPN?')
    expect(vpn_reply).to_contain_text('Банк-Лаб VPN')
    if ai:
        expect(ask(author, 'А что делать, если не получается подключиться?')).to_contain_text('сертификат')
    reply = ask(author, 'Какой профиль выбрать в клиенте VPN?')
    expect(reply).to_contain_text('Учебный контур')

    filename = 'vega-register.docx'
    data = files()[filename]
    with author.expect_file_chooser() as picker:
        author.get_by_role('button', name='Прикрепить', exact=True).click()
    picker.value.set_files([
        {'name': filename, 'mimeType': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'buffer': data},
        {'name': 'справка.txt', 'mimeType': 'text/plain', 'buffer': 'Журнал испытаний содержит запись о маяке Альфа.'.encode()},
    ])
    expect(author.get_by_role('button', name='Убрать из диалога: vega-register')).to_be_visible()
    expect(author.get_by_role('button', name='Убрать из диалога: справка')).to_be_visible()
    author.get_by_role('button', name='Убрать из диалога: справка').click()
    expect(author.get_by_role('button', name='Убрать из диалога: справка')).to_have_count(0)
    reply = ask(author, 'Кто принимает окончательное решение по расхождению между журналом и руководством?')
    expect(reply).to_contain_text(re.compile('архивариус', re.I))
    expect(author.locator('.question').get_by_text(greeting, exact=True)).to_be_visible()
    author.context.grant_permissions(['clipboard-read', 'clipboard-write'])
    reply.get_by_role('button', name='Копировать', exact=True).click()
    expect(author.get_by_text('Ответ скопирован.', exact=True)).to_be_visible()
    assert 'архивариус' in author.evaluate('navigator.clipboard.readText()').casefold()
    reply.get_by_role('button', name='Повторить ответ', exact=True).click()
    expect(author.locator('#composer')).to_have_attribute('aria-busy', 'false')
    expect(reply).to_contain_text(re.compile('архивариус', re.I))
    reply.get_by_role('button', name='1. vega-register', exact=True).click()
    source = author.get_by_role('dialog', name='vega-register')
    expect(source).to_contain_text('Резолюция')
    with author.expect_download() as downloaded:
        source.get_by_role('link', name='Скачать документ', exact=True).click()
    assert downloaded.value.suggested_filename == filename
    assert downloaded.value.path().read_bytes() == data

    url = author.url
    assert 'source=' in url
    stranger = browser.new_page(locale='ru-RU')
    login(stranger, 'defense-stranger', url)
    expect(stranger.get_by_role('dialog')).to_contain_text('Раздел недоступен')
    expect(stranger.get_by_text('архивариус', exact=False)).to_have_count(0)
    source.get_by_role('button', name='Закрыть', exact=True).click()
    if mobile:
        nav_button.click()
    sidebar.get_by_role('button', name='Действия с диалогом').click()
    author.get_by_label('Название диалога').fill('Рабочие инструкции')
    author.get_by_role('button', name='Сохранить название').click()
    expect(author.locator('#page-title')).to_have_text('Рабочие инструкции')
    if mobile and sidebar.is_visible():
        author.get_by_role('button', name='Закрыть боковую панель', exact=True).last.click()
    theme = author.locator('#theme')
    theme.click()
    expect(author.locator('html')).to_have_attribute('data-theme', 'dark')
    if screenshot:
        author.screenshot(path=str(screenshot / ('mobile-dark.png' if mobile else 'desktop-dark.png')))
    if mobile:
        nav_button.click()
    sidebar.get_by_role('button', name='Действия с диалогом').click()
    author.get_by_role('button', name='Удалить диалог', exact=True).click()
    author.get_by_role('button', name='Удалить диалог', exact=True).click()
    expect(author.get_by_role('heading', name='С чем помочь?')).to_be_visible()
    assert not errors, errors
    print(f'PASS: login, unified chat, two attachments, repeat, source, download, ACL, rename, theme, delete ({viewport["width"]}px)')


def verify_management(browser):
    from uuid import uuid4

    name = 'browser-' + uuid4().hex[:8]
    editor = browser.new_page(locale='ru-RU')
    login(editor, 'defense-lead')
    editor.get_by_role('button', name='Пользователи', exact=True).click()
    editor.get_by_role('button', name='Создать пользователя', exact=True).click()
    editor.get_by_role('dialog').get_by_label('Логин').fill(name)
    editor.get_by_label('Начальный пароль').fill(PASSWORD)
    editor.get_by_role('dialog').get_by_role('button', name='Создать пользователя').click()
    row = editor.locator('.record').filter(has_text=name)
    expect(row).to_contain_text('Стажёр поддержки')
    row.get_by_role('button', name='Изменить роль').click()
    editor.get_by_label('Новая роль').select_option('ib')
    editor.get_by_role('button', name='Сохранить роль').click()
    expect(row).to_contain_text('Стажёр ИБ')

    editor.get_by_role('button', name='Документы', exact=True).click()
    editor.get_by_role('button', name='Предложить инструкцию', exact=True).click()
    dialog = editor.get_by_role('dialog')
    dialog.get_by_label('Файл инструкции').set_input_files({
        'name': 'work-note.txt', 'mimeType': 'text/plain', 'buffer': 'Учебная заявка доступна дежурному технику.'.encode(),
    })
    for field, value in (('Название', name), ('Идентификатор', name), ('Операция', name),
                         ('Ответственный', 'Дежурный техник')):
        dialog.get_by_label(field, exact=True).fill(value)
    dialog.get_by_role('button', name='Отправить на проверку').click()
    expect(editor.get_by_text('Инструкция отправлена тимлиду на проверку.')).to_be_visible()
    editor.get_by_role('button', name='Согласования', exact=True).click()
    record = editor.locator('details').filter(has_text=name)
    record.locator('summary').click()
    record.get_by_role('button', name='Утвердить').click()
    expect(record.locator('summary')).to_contain_text('Утверждено')
    editor.get_by_role('button', name='Документы', exact=True).click()
    editor.get_by_role('searchbox', name='Поиск по названию').fill(name)
    expect(editor.get_by_role('heading', name=name, exact=True)).to_be_visible()
    print('PASS: user creation and role change, submission, review, publication, library search')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ai', action='store_true', help='Check a contextual troubleshooting question with a local model')
    parser.add_argument('--management', action='store_true', help='Check lead-only document and user workflows')
    parser.add_argument('--mobile', action='store_true')
    parser.add_argument('--screenshots', type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    executable = os.getenv('KB_CHROMIUM_EXECUTABLE')
    launch = {'executable_path': executable} if executable else {'channel': 'chrome'}
    with sync_playwright() as playwright, playwright.chromium.launch(**launch) as browser:
        expect.set_options(timeout=60000 if args.ai else 15000)
        if args.management:
            verify_management(browser)
        else:
            verify(browser, ai=args.ai, mobile=args.mobile, screenshot=args.screenshots)
