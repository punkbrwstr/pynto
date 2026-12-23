from __future__ import annotations

import json
import os
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from .connection import RedisConnection
from .database import _redis_kwargs_from_env

REDIS_REQUEST_CHANNEL_ENV_VAR = 'PYNTO_REDIS_MESSAGE_REQUEST_CHANNEL'
REDIS_RESPONSE_CHANNEL_ENV_VAR = 'PYNTO_REDIS_MESSAGE_RESPONSE_CHANNEL'
REDIS_DEFAULT_REQUEST_CHANNEL = 'pynto:req'
REDIS_DEFAULT_RESPONSE_CHANNEL = 'pynto:res:{}'

Handler = Callable[[str, dict[str, Any]], Any]
_MESSAGE_BUS: MessageBus | None = None


class MessageBus(ABC):
    @abstractmethod
    def request(
        self,
        request_type: str,
        request: dict[str, Any],
        *,
        encoder: type[json.JSONEncoder] | None = None,
        timeout_seconds: float = 180.0,
    ) -> Any: ...

    @abstractmethod
    def serve(
        self,
        handler: Handler,
        *,
        encoder: type[json.JSONEncoder] | None = None,
    ) -> None: ...


class RedisMessageBus(MessageBus):
    def __init__(
        self,
        connection: RedisConnection | None = None,
        *,
        request_channel: str | None = None,
        response_channel: str | None = None,
    ) -> None:
        self.connection = connection or RedisConnection(**_redis_kwargs_from_env())
        self.request_channel = request_channel or os.environ.get(
            REDIS_REQUEST_CHANNEL_ENV_VAR, REDIS_DEFAULT_REQUEST_CHANNEL
        )
        self.response_channel = response_channel or os.environ.get(
            REDIS_RESPONSE_CHANNEL_ENV_VAR, REDIS_DEFAULT_RESPONSE_CHANNEL
        )

    def request(
        self,
        request_type: str,
        request: dict[str, Any],
        *,
        encoder: type[json.JSONEncoder] | None = None,
        timeout_seconds: float = 180.0,
    ) -> Any:
        req_id = uuid.uuid4().hex[:8]
        payload = {'id': req_id, 'type': request_type}
        payload.update(request)
        pubsub = self.connection.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(self.response_channel.format(req_id))
        self.connection.publish(self.request_channel, json.dumps(payload, cls=encoder))
        deadline = time.monotonic() + timeout_seconds
        try:
            while time.monotonic() < deadline:
                message = pubsub.get_message()
                if message:
                    response = json.loads(message['data'])
                    if 'error' in response:
                        raise Exception(response['error'])
                    return response['response']
                time.sleep(0.001)
        finally:
            pubsub.close()
        raise OSError(f'Response timeout for request #{req_id}')

    def serve(
        self,
        handler: Handler,
        *,
        encoder: type[json.JSONEncoder] | None = None,
    ) -> None:
        pubsub = self.connection.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(self.request_channel)
        try:
            while True:
                message = pubsub.get_message()
                if message:
                    payload = json.loads(message['data'])
                    req_type = payload.pop('type')
                    req_id = payload.pop('id')
                    try:
                        response = {'response': handler(req_type, payload)}
                    except Exception as error:
                        response = {'error': str(error)}
                    self.connection.publish(
                        self.response_channel.format(req_id),
                        json.dumps(response, cls=encoder),
                    )
                time.sleep(0.001)
        finally:
            pubsub.close()


def get_message_bus() -> MessageBus:
    global _MESSAGE_BUS
    bus = os.environ.get('PYNTO_MESSAGE_BUS', '').lower()
    if bus not in ('', 'redis'):
        raise ValueError(
            f'Unsupported PYNTO_MESSAGE_BUS={bus!r}; use redis. SQS support was removed.'
        )
    if _MESSAGE_BUS is None:
        _MESSAGE_BUS = RedisMessageBus()
    return _MESSAGE_BUS


def set_message_bus(message_bus: MessageBus) -> MessageBus:
    global _MESSAGE_BUS
    _MESSAGE_BUS = message_bus
    return _MESSAGE_BUS


def use_redis_message_bus(**kwargs: Any) -> MessageBus:
    return set_message_bus(RedisMessageBus(**kwargs))
