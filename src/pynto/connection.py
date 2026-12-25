from __future__ import annotations

import logging
import os
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, cast

import redis
from redis.connection import UnixDomainSocketConnection

from . import _native

logger = logging.getLogger(__name__)
SQLITE_DEFAULT_PATH = '.pynto/pynto.sqlite3'
type _KeyMapping[T] = Mapping[str, T] | Mapping[bytes, T] | Mapping[str | bytes, T]


class UnsupportedConnectionFeature(NotImplementedError):
    pass


def _to_bytes(value: Any) -> bytes:
    return value if isinstance(value, bytes) else str(value).encode()


def _prefix_upper_bound(prefix: bytes) -> bytes | None:
    for i in range(len(prefix) - 1, -1, -1):
        if prefix[i] != 0xFF:
            return prefix[:i] + bytes([prefix[i] + 1])
    return None


def _prefix_command(set_key: str, prefix: str | bytes) -> tuple[object, ...]:
    lower = prefix.encode() if isinstance(prefix, str) else prefix
    upper = _prefix_upper_bound(lower)
    return ('ZRANGEBYLEX', set_key, b'[' + lower, b'(' + upper if upper else b'+')


class Batch(ABC):
    @abstractmethod
    def delete(self, key: bytes) -> None: ...

    @abstractmethod
    def remove_set_members(self, set_key: str, *members: bytes) -> None: ...

    @abstractmethod
    def add_set_members(self, set_key: str, members: Iterable[bytes]) -> None: ...

    @abstractmethod
    def set_range(self, key: bytes, offset: int, value: Any) -> None: ...

    @abstractmethod
    def get_range(self, key: bytes, start: int, stop: int) -> None: ...

    @abstractmethod
    def execute(self) -> list[Any]: ...

    def set(self, key: bytes, value: Any) -> None:
        self.delete(key)
        self.set_range(key, 0, value)

    def hmset(self, key: str | bytes, mapping: _KeyMapping[Any]) -> None:
        raise UnsupportedConnectionFeature('Hash writes are not supported')

    def hmget(self, key: str, fields: Iterable[str]) -> None:
        raise UnsupportedConnectionFeature('Hash reads are not supported')

    def hgetall(self, key: str) -> None:
        raise UnsupportedConnectionFeature('Hash reads are not supported')

    def zrevrangebylex(
        self,
        set_key: str,
        max_: bytes | str,
        min_: bytes | str,
        start: int | None = None,
        num: int | None = None,
    ) -> None:
        raise UnsupportedConnectionFeature('Lexical set reads are not supported')


class Connection(ABC):
    @abstractmethod
    def set_members(self, set_key: str | bytes) -> list[bytes]: ...

    @abstractmethod
    def set_members_by_prefix(self, set_key: str, prefix: str) -> list[bytes]: ...

    @abstractmethod
    def get(self, key: bytes) -> bytes: ...

    @abstractmethod
    def batch(self) -> Batch: ...

    def clear(self) -> bool:
        return False

    def close(self) -> None:
        pass

    def pipeline(self) -> Batch:
        return self.batch()

    def hmset(self, key: str | bytes, mapping: _KeyMapping[Any]) -> None:
        raise UnsupportedConnectionFeature('Hash writes are not supported')

    def hmget(self, key: str, fields: Iterable[str]) -> list[bytes | None]:
        raise UnsupportedConnectionFeature('Hash reads are not supported')

    def hgetall(self, key: str | bytes) -> dict[bytes, bytes]:
        raise UnsupportedConnectionFeature('Hash reads are not supported')

    def hdel(self, key: str, field: str) -> None:
        raise UnsupportedConnectionFeature('Hash writes are not supported')

    def hash_keys(self, prefix: str = '') -> list[str]:
        raise UnsupportedConnectionFeature('Hash key listing is not supported')

    def zadd(self, set_key: str | bytes, mapping: _KeyMapping[float]) -> None:
        raise UnsupportedConnectionFeature('Lexical set writes are not supported')

    def zrem(self, set_key: str, *members: str) -> None:
        raise UnsupportedConnectionFeature('Lexical set writes are not supported')

    def zrevrangebylex(
        self,
        set_key: str,
        max_: bytes | str,
        min_: bytes | str,
        start: int | None = None,
        num: int | None = None,
    ) -> list[bytes]:
        raise UnsupportedConnectionFeature('Lexical set reads are not supported')

    def lex_set_keys(self, prefix: str = '') -> list[str]:
        raise UnsupportedConnectionFeature('Lexical set key listing is not supported')

    def delete(self, key: bytes | str) -> None:
        raise UnsupportedConnectionFeature('Key deletion is not supported')

    def incr(self, key: str) -> int:
        raise UnsupportedConnectionFeature('Counters are not supported')

    def publish(self, channel: str, message: str) -> int:
        raise UnsupportedConnectionFeature(
            'Pub/sub is only supported by RedisConnection'
        )

    def pubsub(self, **kwargs: Any) -> Any:
        raise UnsupportedConnectionFeature(
            'Pub/sub is only supported by RedisConnection'
        )


class _CommandBatch(Batch):
    def __init__(self, connection: _NativeConnection) -> None:
        self._connection = connection
        self._commands: list[tuple[object, ...]] = []

    def delete(self, key: bytes) -> None:
        self._commands.append(('DEL', key))

    def remove_set_members(self, set_key: str, *members: bytes) -> None:
        self._commands.append(('ZREM', set_key, *members))

    def add_set_members(self, set_key: str, members: Iterable[bytes]) -> None:
        values = tuple(item for member in members for item in (0, member))
        if not values and isinstance(self._connection, RedisConnection):
            raise redis.exceptions.DataError(
                'ZADD requires at least one element/score pair'
            )
        self._commands.append(('ZADD', set_key, *values))

    def set_range(self, key: bytes, offset: int, value: Any) -> None:
        self._commands.append(('SETRANGE', key, offset, value))

    def set(self, key: bytes, value: Any) -> None:
        self._commands.append(('SET', key, value))

    def get_range(self, key: bytes, start: int, stop: int) -> None:
        self._commands.append(('GETRANGE', key, start, stop))

    def hmset(self, key: str | bytes, mapping: _KeyMapping[Any]) -> None:
        self._commands.append(self._connection._hash_command(key, mapping))

    def hmget(self, key: str, fields: Iterable[str]) -> None:
        self._commands.append(('HMGET', key, *fields))

    def hgetall(self, key: str) -> None:
        self._commands.append(('HGETALL', key))

    def zrevrangebylex(
        self,
        set_key: str,
        max_: bytes | str,
        min_: bytes | str,
        start: int | None = None,
        num: int | None = None,
    ) -> None:
        self._commands.append(
            self._connection._lex_command(set_key, max_, min_, start, num)
        )

    def execute(self) -> list[Any]:
        commands, self._commands = self._commands, []
        results = self._connection._execute(commands, transaction=True)
        if isinstance(self._connection, SQLiteConnection):
            return [
                value
                if command[0] in ('GETRANGE', 'HMGET', 'HGETALL', 'ZREVRANGEBYLEX')
                else None
                for command, value in zip(commands, results, strict=True)
            ]
        return results


class RedisBatch(_CommandBatch):
    pass


class SQLiteBatch(_CommandBatch):
    pass


class _NativeConnection(Connection):
    _store: _native.RedisStore | _native.SQLiteStore | None
    transport: str

    def _execute(
        self,
        commands: list[tuple[object, ...]],
        *,
        transaction: bool = False,
        views: bool = False,
    ) -> list[Any]:
        raise NotImplementedError

    @staticmethod
    def _responses(commands: list[tuple[object, ...]], values: list[Any]) -> list[Any]:
        for i, command in enumerate(commands):
            if command[0] == 'HGETALL':
                fields = values[i]
                if len(fields) % 2:
                    raise redis.exceptions.InvalidResponse(
                        'Odd HGETALL response length'
                    )
                values[i] = dict(zip(fields[::2], fields[1::2], strict=True))
        return values

    def set_members(self, set_key: str | bytes) -> list[bytes]:
        return cast(list[bytes], self._execute([('ZRANGE', set_key, 0, -1)])[0])

    def set_members_by_prefix(self, set_key: str, prefix: str | bytes) -> list[bytes]:
        return cast(list[bytes], self._execute([_prefix_command(set_key, prefix)])[0])

    def get(self, key: bytes) -> bytes:
        return cast(bytes, self._execute([('GET', key)])[0])

    def _hash_command(
        self, key: str | bytes, mapping: _KeyMapping[Any]
    ) -> tuple[object, ...]:
        if not mapping:
            raise redis.exceptions.DataError("'hset' with no key value pairs")
        return ('HSET', key, *(item for pair in mapping.items() for item in pair))

    def hmset(self, key: str | bytes, mapping: _KeyMapping[Any]) -> None:
        self._execute([self._hash_command(key, mapping)])

    def hmget(self, key: str, fields: Iterable[str]) -> list[bytes | None]:
        return cast(list[bytes | None], self._execute([('HMGET', key, *fields)])[0])

    def hgetall(self, key: str | bytes) -> dict[bytes, bytes]:
        return cast(dict[bytes, bytes], self._execute([('HGETALL', key)])[0])

    def hdel(self, key: str, field: str) -> None:
        self._execute([('HDEL', key, field)])

    def zadd(self, set_key: str | bytes, mapping: _KeyMapping[float]) -> None:
        values = tuple(
            item for member, score in mapping.items() for item in (score, member)
        )
        if not values and isinstance(self, RedisConnection):
            raise redis.exceptions.DataError(
                'ZADD requires at least one element/score pair'
            )
        self._execute([('ZADD', set_key, *values)])

    def zrem(self, set_key: str, *members: str) -> None:
        self._execute([('ZREM', set_key, *members)])

    def _lex_command(
        self,
        set_key: str,
        max_: bytes | str,
        min_: bytes | str,
        start: int | None,
        num: int | None,
    ) -> tuple[object, ...]:
        result: tuple[object, ...] = ('ZREVRANGEBYLEX', set_key, max_, min_)
        if start is not None or num is not None:
            if isinstance(self, RedisConnection) and (start is None or num is None):
                raise redis.exceptions.DataError('start and num must both be specified')
            result += ('LIMIT', start or 0, -1 if num is None else num)
        return result

    def zrevrangebylex(
        self,
        set_key: str,
        max_: bytes | str,
        min_: bytes | str,
        start: int | None = None,
        num: int | None = None,
    ) -> list[bytes]:
        return cast(
            list[bytes],
            self._execute([self._lex_command(set_key, max_, min_, start, num)])[0],
        )

    def delete(self, key: bytes | str) -> None:
        self._execute([('DEL', key)])

    def stats(self, reset: bool = False) -> dict[str, int | str]:
        result: dict[str, int | str] = {'transport': self.transport}
        if self._store is not None:
            result.update(self._store.stats(reset))
        return result


def _redis_error(error: _native.StorageError) -> Exception:
    message = str(error)
    if error.code == -100:
        prefix = message.split(' ', 1)[0]
        category = {
            'NOAUTH': redis.exceptions.AuthenticationError,
            'WRONGPASS': redis.exceptions.AuthenticationError,
            'NOPERM': redis.exceptions.NoPermissionError,
            'READONLY': redis.exceptions.ReadOnlyError,
            'EXECABORT': redis.exceptions.ExecAbortError,
        }.get(prefix, redis.exceptions.ResponseError)
        return category(message)
    if error.code == 6 or 'timed out' in message.lower():
        return redis.exceptions.TimeoutError(message)
    if error.code == 4:
        return redis.exceptions.InvalidResponse(message)
    return redis.exceptions.ConnectionError(message)


class RedisConnection(_NativeConnection):
    def __init__(self, **kwargs: Any) -> None:
        options = dict(kwargs)
        self.read_only = bool(options.pop('read_only', False))
        allowed_reads = options.pop('allowed_reads', None)
        options.setdefault('protocol', 2)
        if 'path' in options:
            options['connection_class'] = UnixDomainSocketConnection
        self._pool = redis.ConnectionPool(**options)
        self._redis = redis.Redis(connection_pool=self._pool)
        native_options = {
            'host',
            'port',
            'path',
            'username',
            'password',
            'db',
            'socket_connect_timeout',
            'socket_timeout',
            'max_connections',
            'client_name',
            'socket_keepalive',
            'protocol',
            'encoding',
            'encoding_errors',
            'decode_responses',
            'read_only',
            'allowed_reads',
        }
        reasons = sorted(set(kwargs) - native_options)
        if kwargs.get('decode_responses'):
            reasons.append('decode_responses')
        if kwargs.get('encoding', 'utf-8').lower().replace('_', '-') not in (
            'utf-8',
            'utf8',
        ):
            reasons.append('encoding')
        if kwargs.get('encoding_errors', 'strict') != 'strict':
            reasons.append('encoding_errors')
        if int(kwargs.get('protocol', 2)) != 2:
            reasons.append('protocol')
        if os.name == 'nt' and 'path' in kwargs:
            reasons.append('Windows Unix socket')
        for name in ('socket_timeout', 'socket_connect_timeout'):
            if kwargs.get(name) == 0:
                reasons.append(f'zero {name}')
        self.compatibility_reason = ', '.join(reasons)
        self._store = None
        if reasons:
            if self.read_only or allowed_reads is not None:
                raise ValueError(
                    'read_only and allowed_reads require native Redis transport'
                )
            self.transport = 'redis-py'
            logger.info('Redis compatibility transport: %s', self.compatibility_reason)
        else:
            settings = {
                name: value
                for name, value in kwargs.items()
                if name in {'host', 'path', 'username', 'password', 'client_name'}
            }
            for name in ('port', 'db', 'max_connections'):
                if kwargs.get(name) is not None:
                    settings[name] = int(kwargs[name])
            settings.update(
                connect_timeout=kwargs.get('socket_connect_timeout'),
                socket_timeout=kwargs.get('socket_timeout'),
                keepalive=bool(kwargs.get('socket_keepalive', False)),
                read_only=self.read_only,
                allowed_reads=allowed_reads,
            )
            self._store = _native.RedisStore(**settings)
            self.transport = 'native-hiredis'

    @property
    def _client(self) -> redis.Redis:
        return self._redis

    def _execute(
        self,
        commands: list[tuple[object, ...]],
        *,
        transaction: bool = False,
        views: bool = False,
    ) -> list[Any]:
        if self._store is None:
            pipeline = self._client.pipeline(transaction=transaction)
            for command in commands:
                pipeline.execute_command(*command)
            return pipeline.execute()
        try:
            values = self._store.execute(commands, transaction=transaction, views=views)
        except _native.StorageError as error:
            raise _redis_error(error) from error
        except TypeError as error:
            raise redis.exceptions.DataError(str(error)) from error
        return self._responses(commands, values)

    def batch(self) -> Batch:
        return RedisBatch(self)

    def _keys(self, prefix: str, kind: str) -> list[str]:
        pattern = (
            ''.join('\\' + char if char in '*?[]\\' else char for char in prefix) + '*'
        )
        cursor = 0
        keys: list[str] = []
        while True:
            cursor_value, found = self._execute(
                [('SCAN', cursor, 'MATCH', pattern, 'TYPE', kind, 'COUNT', 1000)]
            )[0]
            keys.extend(key.decode() for key in found)
            cursor = int(cursor_value)
            if not cursor:
                return keys

    def hash_keys(self, prefix: str = '') -> list[str]:
        return self._keys(prefix, 'hash')

    def lex_set_keys(self, prefix: str = '') -> list[str]:
        return self._keys(prefix, 'zset')

    def incr(self, key: str) -> int:
        return cast(int, self._execute([('INCR', key)])[0])

    def publish(self, channel: str, message: str) -> int:
        if self.read_only:
            raise redis.exceptions.ReadOnlyError('READONLY native store')
        return self._client.publish(channel, message)

    def pubsub(self, **kwargs: Any) -> Any:
        return self._client.pubsub(**kwargs)

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
        self._redis.close()
        self._pool.disconnect()

    def __getattr__(self, name: str) -> Any:
        if vars(self).get('read_only', False):
            raise redis.exceptions.ReadOnlyError(
                f'READONLY native store does not forward {name!r}'
            )
        return getattr(self._client, name)


class SQLiteConnection(_NativeConnection):
    transport = 'native-sqlite'

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        timeout: float = 5,
        read_only: bool = False,
        allowed_reads: Iterable[Iterable[object]] | None = None,
    ) -> None:
        self.read_only = read_only
        self.path = Path(
            path or os.environ.get('PYNTO_SQLITE_PATH', SQLITE_DEFAULT_PATH)
        )
        if not read_only and str(self.path) != ':memory:':
            self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._store = _native.SQLiteStore(
                str(self.path),
                timeout=timeout,
                read_only=read_only,
                allowed_reads=allowed_reads,
            )
        except _native.StorageError as error:
            raise self._error(error) from error

    @staticmethod
    def _error(error: _native.StorageError) -> sqlite3.Error:
        code = error.code & 255
        category = (
            sqlite3.IntegrityError
            if code == sqlite3.SQLITE_CONSTRAINT
            else sqlite3.ProgrammingError
            if code == sqlite3.SQLITE_MISUSE
            else sqlite3.DatabaseError
            if code
            in (
                sqlite3.SQLITE_CORRUPT,
                sqlite3.SQLITE_NOTADB,
                sqlite3.SQLITE_SCHEMA,
            )
            else sqlite3.OperationalError
        )
        result = category(str(error))
        result.sqlite_errorcode = error.code
        return result

    def _execute(
        self,
        commands: list[tuple[object, ...]],
        *,
        transaction: bool = False,
        views: bool = False,
    ) -> list[Any]:
        assert self._store is not None
        try:
            values = self._store.execute(commands, transaction=transaction, views=views)
        except _native.StorageError as error:
            raise self._error(error) from error
        return self._responses(commands, values)

    def _hash_command(
        self, key: str | bytes, mapping: _KeyMapping[Any]
    ) -> tuple[object, ...]:
        return (
            'HSET',
            key,
            *(
                item
                for field, value in mapping.items()
                for item in (field, _to_bytes(value))
            ),
        )

    def get(self, key: bytes) -> bytes:
        value = super().get(key)
        return b'' if value is None else value

    def batch(self) -> Batch:
        return SQLiteBatch(self)

    def hash_keys(self, prefix: str = '') -> list[str]:
        return [key.decode() for key in self._execute([('PYNTO.HASHKEYS', prefix)])[0]]

    def lex_set_keys(self, prefix: str = '') -> list[str]:
        return [key.decode() for key in self._execute([('PYNTO.LEXKEYS', prefix)])[0]]

    def clear(self) -> bool:
        self._execute([('FLUSHDB',)])
        return True

    def close(self) -> None:
        assert self._store is not None
        _native_call(self, self._store.close)


_NATIVE_HOOKS: dict[type[Connection], dict[str, object]] = {
    cls: {
        name: getattr(cls, name)
        for name in (
            '_execute',
            'set_members_by_prefix',
            'set_members',
            'batch',
            'get',
            'delete',
            'hash_keys',
            'lex_set_keys',
            'hgetall',
            'hmset',
            'zadd',
        )
    }
    for cls in (RedisConnection, SQLiteConnection)
}


def _native_store(
    connection: Connection,
    methods: tuple[str, ...] = (),
) -> _native.RedisStore | _native.SQLiteStore | None:
    hooks = _NATIVE_HOOKS.get(type(connection))
    if hooks is None or not isinstance(connection, _NativeConnection):
        return None
    for name in ('_execute', *methods):
        if (
            name in vars(connection)
            or getattr(type(connection), name) is not hooks[name]
        ):
            return None
    return connection._store


def _native_call[T](
    connection: Connection, operation: Callable[..., T], *args: object
) -> T:
    try:
        return operation(*args)
    except _native.StorageError as error:
        raise _storage_error(connection, error) from error


def _storage_error(connection: Connection, error: _native.StorageError) -> Exception:
    if error.backend == 'redis':
        return _redis_error(error)
    if error.backend == 'sqlite':
        return (
            connection._error(error)
            if isinstance(connection, SQLiteConnection)
            else SQLiteConnection._error(error)
        )
    return error
