"""Real model clients. External requests require explicit operator opt-in."""
from dataclasses import dataclass
import ipaddress
import json
import os
import ssl
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler, ProxyHandler
from uuid import uuid4


DEFAULT_LOCAL_MODEL = 'qwen3.5:4b'

class ModelError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class ModelConfig:
    provider: str = 'local'
    model: str = DEFAULT_LOCAL_MODEL
    base_url: str = 'http://127.0.0.1:11434/v1'
    external_enabled: bool = False
    timeout: float = 120
    local_api: str = 'openai'
    think: bool | None = None

    @classmethod
    def from_env(cls):
        provider = os.getenv('LLM_PROVIDER', 'local')
        base_url = os.getenv('LLM_BASE_URL', 'http://127.0.0.1:11434/v1')
        model = os.getenv('LLM_MODEL', 'GigaChat' if provider == 'gigachat' else DEFAULT_LOCAL_MODEL)
        think = os.getenv('LLM_THINK')
        return cls(provider=provider,
                   model=model,
                   base_url=base_url,
                   external_enabled=os.getenv('ALLOW_EXTERNAL_LLM', 'false').lower() == 'true',
                   timeout=float(os.getenv('LLM_TIMEOUT', '120')),
                   think=(think.lower() == 'true' if think is not None else
                          False if provider == 'local' and model == DEFAULT_LOCAL_MODEL else None),
                   local_api=os.getenv('LLM_LOCAL_API', 'ollama' if urlparse(base_url).port == 11434 else 'openai'))


def local_url(url):
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
        return False
    if parsed.hostname in ('localhost', 'ollama', 'llama'):
        return True
    try:
        address = ipaddress.ip_address(parsed.hostname)
        return address.is_loopback or address.is_private and not address.is_unspecified
    except ValueError:
        return False


class ModelClient:
    def __init__(self, config=None):
        self.config = config or ModelConfig.from_env()
        self._token = None
        self._expires = 0
        self._lock = threading.Lock()
        if self.config.provider not in ('local', 'gigachat'):
            raise ModelError('Неизвестный LLM_PROVIDER. Используйте local или gigachat.')
        if self.config.provider == 'local' and self.config.local_api not in ('ollama', 'openai'):
            raise ModelError('Для LLM_LOCAL_API выберите ollama или openai.')
        if self.config.provider == 'local' and not local_url(self.config.base_url):
            raise ModelError('Для локальной модели нужен loopback/private IP или имя сервиса ollama/llama.')
        if self.config.provider == 'gigachat' and not self.config.external_enabled:
            raise ModelError('Внешняя модель отключена. Нужен ALLOW_EXTERNAL_LLM=true.')

    def request(self, url, body, headers=None, form=False):
        headers = dict(headers or {})
        headers.setdefault('Content-Type', 'application/x-www-form-urlencoded' if form else 'application/json')
        payload = urlencode(body).encode() if form else json.dumps(body, ensure_ascii=False).encode()
        ca = os.getenv('GIGACHAT_CA_BUNDLE') if self.config.provider == 'gigachat' else None
        context = ssl.create_default_context(cafile=ca)
        handlers = [NoRedirect(), HTTPSHandler(context=context)]
        if self.config.provider == 'local':
            handlers.append(ProxyHandler({}))
        opener = build_opener(*handlers)
        try:
            with opener.open(Request(url, payload, headers, method='POST'), timeout=self.config.timeout) as response:
                raw = response.read(1_000_001)
                if len(raw) > 1_000_000:
                    raise ModelError('Модель вернула слишком большой ответ.')
                return json.loads(raw)
        except HTTPError as error:
            # Do not echo remote bodies: they may contain credentials or context.
            raise ModelError(f'Сервис модели вернул HTTP {error.code}.') from None
        except (URLError, TimeoutError, OSError, ValueError):
            raise ModelError('Не удалось получить ответ модели. Проверьте адрес, запуск модели и доверенные сертификаты.') from None

    def gigachat_token(self):
        supplied = os.getenv('GIGACHAT_ACCESS_TOKEN')
        if supplied:
            return supplied
        credentials = os.getenv('GIGACHAT_CREDENTIALS')
        if not credentials:
            raise ModelError('Задайте GIGACHAT_CREDENTIALS или GIGACHAT_ACCESS_TOKEN в окружении сервера.')
        with self._lock:
            if self._token and time.time() < self._expires - 60:
                return self._token
            result = self.request('https://ngw.devices.sberbank.ru:9443/api/v2/oauth',
                                  {'scope': os.getenv('GIGACHAT_SCOPE', 'GIGACHAT_API_PERS')},
                                  {'Authorization': 'Basic ' + credentials, 'RqUID': str(uuid4())}, form=True)
            try:
                self._token = result['access_token']
                self._expires = float(result['expires_at']) / 1000
            except (KeyError, TypeError, ValueError):
                raise ModelError('Некорректный ответ авторизации GigaChat.') from None
            return self._token

    def complete(self, messages, schema=None, *, max_tokens=None):
        native = self.config.provider == 'local' and self.config.local_api == 'ollama'
        body = {'model': self.config.model, 'messages': messages, 'stream': False}
        if native:
            url = self.config.base_url.rstrip('/').removesuffix('/v1') + '/api/chat'
            headers = {}
            body.update(format=schema or 'json', options={'temperature': 0, 'num_predict': max_tokens or 520})
            if self.config.think is not None:
                body['think'] = self.config.think
        elif self.config.provider == 'gigachat':
            url = 'https://gigachat.devices.sberbank.ru/api/v1/chat/completions'
            headers = {'Authorization': 'Bearer ' + self.gigachat_token()}
        else:
            url = self.config.base_url.rstrip('/') + '/chat/completions'
            headers = {}
            body['response_format'] = ({'type': 'json_schema', 'json_schema': {'name': 'kb_answer', 'strict': True, 'schema': schema}}
                                       if schema else {'type': 'json_object'})
        if not native:
            body.update(temperature=0, max_tokens=max_tokens or 900)
        result = self.request(url, body, headers)
        try:
            message = result['message'] if native else result['choices'][0]['message']
            content = message['content']
            if not isinstance(content, str):
                raise ValueError
            return content
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelError('Модель вернула ответ неизвестного формата.') from None
