from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import pickle
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, closing
from numbers import Integral, Real
from pathlib import Path


def _digest(value: object) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()


def _payload_bytes(value: object) -> int:
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, (list, tuple)):
        return sum(_payload_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(
            _payload_bytes(key) + _payload_bytes(item) for key, item in value.items()
        )
    return 0


def _encode(value: object) -> object:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return {'float': float(value).hex()}
    if isinstance(value, str):
        return str(value)
    if isinstance(value, bytes):
        return {'bytes': base64.b64encode(value).decode('ascii')}
    if isinstance(value, tuple):
        return {'tuple': [_encode(item) for item in value]}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {'dict': [[_encode(key), _encode(item)] for key, item in value.items()]}
    raise TypeError(f'Unsupported captured-read value: {type(value).__name__}')


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if len(value) != 1:
            raise ValueError('Malformed captured-read value')
        tag, content = next(iter(value.items()))
        if tag == 'bytes':
            return base64.b64decode(content, validate=True)
        if tag == 'float':
            return float.fromhex(content)
        if tag == 'tuple':
            return tuple(_decode(item) for item in content)
        if tag == 'dict':
            return {_decode(key): _decode(item) for key, item in content}
        raise ValueError('Unknown captured-read value type')
    return value


class ReadSnapshot:
    def __init__(self):
        self.responses = {}
        self.requests = {}

    @staticmethod
    def key(method, args, kwargs):
        return _digest((method, _encode(args), _encode(kwargs)))

    def record(self, method, args, kwargs, result) -> None:
        key = self.key(method, args, kwargs)
        encoded = _encode(result)
        if key in self.responses and self.responses[key] != encoded:
            raise RuntimeError('Database responses changed during read capture')
        self.responses[key] = encoded
        self.requests[key] = [method, _encode(args), _encode(kwargs)]

    def permit(self, method, args, kwargs) -> None:
        key = self.key(method, args, kwargs)
        if key not in self.responses:
            raise KeyError(f'No captured response for {method} ({key})')

    def read(self, method, args, kwargs):
        key = self.key(method, args, kwargs)
        self.permit(method, args, kwargs)
        return _decode(self.responses[key])

    def reads(self):
        if self.responses.keys() != self.requests.keys():
            raise ValueError('SQLite replay requires a format 2 captured-read file')
        for key, request in self.requests.items():
            if not isinstance(request, list) or len(request) != 3:
                raise ValueError('Malformed captured request')
            method, args, kwargs = request
            args, kwargs = _decode(args), _decode(kwargs)
            if (
                method not in ReadOnlyConnection._reads | {'get_range'}
                or not isinstance(args, tuple)
                or not isinstance(kwargs, dict)
                or self.key(method, args, kwargs) != key
            ):
                raise ValueError('Malformed captured request')
            yield method, args, kwargs, _decode(self.responses[key])

    def versions(self):
        return {
            _digest((method, args, kwargs)): _digest(result)
            for method, args, kwargs, result in self.reads()
            if method != 'get_range'
        }

    def save(self, path: Path) -> None:
        complete = self.responses.keys() == self.requests.keys()
        path.write_text(
            json.dumps(
                {
                    'format': 2 if complete else 1,
                    'responses': self.responses,
                    **({'requests': self.requests} if complete else {}),
                },
                separators=(',', ':'),
                allow_nan=False,
            ),
            encoding='utf-8',
        )

    @classmethod
    def load(cls, path: Path):
        document = json.loads(path.read_text(encoding='utf-8'))
        if (
            not isinstance(document, dict)
            or document.get('format') not in (1, 2)
            or not isinstance(document.get('responses'), dict)
            or (
                document['format'] == 2
                and not isinstance(document.get('requests'), dict)
            )
        ):
            raise ValueError('Unsupported captured-read format')
        result = cls()
        result.responses = document['responses']
        result.requests = document.get('requests', {})
        return result


class ReadOnlyConnection:
    _reads = frozenset(
        (
            'get',
            'hmget',
            'hgetall',
            'hash_keys',
            'set_members',
            'set_members_by_prefix',
            'zrevrangebylex',
            'lex_set_keys',
        )
    )

    def __init__(
        self,
        connection,
        *,
        snapshot: ReadSnapshot | None = None,
        guard: ReadSnapshot | None = None,
    ):
        self.connection = connection
        self.snapshot = snapshot
        self.guard = guard
        self.versions: dict[str, str] = guard.versions() if guard else {}
        self.reset_metrics()

    def reset_metrics(self) -> None:
        self.commands: Counter[str] = Counter()
        self.batches = 0
        self.transport_seconds = 0.0
        self.payload_bytes = 0

    def record(self, method, args, kwargs, result) -> None:
        self.commands[method] += 1
        self.payload_bytes += _payload_bytes(result)
        if self.snapshot is not None:
            self.snapshot.record(method, args, kwargs, result)
        if method == 'get_range' or self.guard is not None:
            return
        key, value = _digest((method, args, kwargs)), _digest(result)
        previous = self.versions.get(key)
        if previous is not None and previous != value:
            raise RuntimeError('Database metadata changed during the benchmark')
        self.versions[key] = value

    def __getattr__(self, name):
        if name not in self._reads:
            raise RuntimeError(f'Benchmark connection does not permit {name!r}')
        method = getattr(self.connection, name)

        def read(*args, **kwargs):
            if self.guard is not None:
                self.guard.permit(name, args, kwargs)
            started = time.perf_counter()
            result = method(*args, **kwargs)
            self.transport_seconds += time.perf_counter() - started
            self.batches += 1
            self.record(name, args, kwargs, result)
            return result

        return read

    def batch(self):
        return ReadOnlyBatch(self, self.connection.batch())

    def pipeline(self):
        return ReadOnlyBatch(self, self.connection.pipeline())

    def metrics(self) -> dict:
        return {
            'commands': dict(self.commands),
            'batches': self.batches,
            'transport_seconds': self.transport_seconds,
            'payload_bytes': self.payload_bytes,
        }

    def fingerprint(self) -> str:
        return _digest(sorted(self.versions.items()))


class ReadOnlyBatch:
    def __init__(self, connection, batch):
        self.connection = connection
        self.batch = batch
        self.operations = []

    def __getattr__(self, name):
        if name not in ('get_range', 'hmget', 'hgetall', 'zrevrangebylex'):
            raise RuntimeError(f'Benchmark batch does not permit {name!r}')
        method = getattr(self.batch, name)

        def enqueue(*args, **kwargs):
            if self.connection.guard is not None:
                self.connection.guard.permit(name, args, kwargs)
            result = method(*args, **kwargs)
            self.operations.append(
                (name, _decode(_encode(args)), _decode(_encode(kwargs)))
            )
            return self if result is self.batch else result

        return enqueue

    def execute(self):
        started = time.perf_counter()
        result = self.batch.execute()
        self.connection.transport_seconds += time.perf_counter() - started
        if self.operations:
            self.connection.batches += 1
        if len(result) != len(self.operations):
            raise ValueError('Database batch response count mismatch')
        for (name, args, kwargs), value in zip(self.operations, result):
            self.connection.record(name, args, kwargs, value)
        self.operations.clear()
        return result


class ReplayConnection:
    def __init__(self, snapshot: ReadSnapshot):
        self.snapshot = snapshot

    def __getattr__(self, name):
        if name not in ReadOnlyConnection._reads:
            raise RuntimeError(f'Read replay does not permit {name!r}')
        return lambda *args, **kwargs: self.snapshot.read(name, args, kwargs)

    def batch(self):
        return ReplayBatch(self.snapshot)

    def pipeline(self):
        return self.batch()


class ReplayBatch:
    def __init__(self, snapshot: ReadSnapshot):
        self.snapshot = snapshot
        self.operations = []

    def __getattr__(self, name):
        if name not in ('get_range', 'hmget', 'hgetall', 'zrevrangebylex'):
            raise RuntimeError(f'Read replay batch does not permit {name!r}')

        def enqueue(*args, **kwargs):
            self.operations.append((name, args, kwargs))
            return self

        return enqueue

    def execute(self):
        result = [
            self.snapshot.read(method, args, kwargs)
            for method, args, kwargs in self.operations
        ]
        self.operations.clear()
        return result


def _bytes(value):
    return value.encode() if isinstance(value, str) else value


def _prefix_read(set_key, prefix):
    prefix = _bytes(prefix)
    upper = None
    for i in range(len(prefix) - 1, -1, -1):
        if prefix[i] != 255:
            upper = prefix[:i] + bytes([prefix[i] + 1])
            break
    return ('ZRANGEBYLEX', set_key, b'[' + prefix, b'(' + upper if upper else b'+')


def _lex_read(set_key, max_, min_, start=None, num=None):
    if (start is None) != (num is None):
        raise ValueError('Both lexical offset and count are required')
    return ('ZREVRANGEBYLEX', set_key, max_, min_) + (
        () if start is None else ('LIMIT', start, num)
    )


def _read_command(method, args, kwargs):
    methods = {
        'get': lambda key: ('GET', key),
        'get_range': lambda key, start, stop: ('GETRANGE', key, start, stop),
        'hmget': lambda key, fields: ('HMGET', key, *fields),
        'hgetall': lambda key: ('HGETALL', key),
        'set_members': lambda set_key: ('ZRANGE', set_key, 0, -1),
        'set_members_by_prefix': _prefix_read,
        'zrevrangebylex': _lex_read,
        'hash_keys': lambda prefix='': ('PYNTO.HASHKEYS', prefix),
        'lex_set_keys': lambda prefix='': ('PYNTO.LEXKEYS', prefix),
    }
    return methods[method](*args, **kwargs)


def _legacy_prefix(prefix):
    prefix = _bytes(prefix)
    if len(prefix) < 96:
        return prefix
    result = prefix[:96] + b'\0' * 160
    rest = prefix[96:]
    if len(rest) < 64:
        return result + rest
    result += rest[:64] + b'\0' * 64
    rest = rest[64:]
    return result + rest + (b'\0' * 64 if len(rest) == 64 else b'')


def _seed_sqlite(snapshot, path):
    blobs, hashes, members, whole_hashes = {}, {}, set(), {}
    allowed = []
    for method, args, kwargs, result in snapshot.reads():
        command = _read_command(method, args, kwargs)
        allowed.append(command)
        key = command[1]
        if method in ('get', 'get_range'):
            if result is not None:
                start = 0 if method == 'get' else int(command[2])
                if start < 0:
                    raise ValueError(
                        'SQLite replay requires nonnegative captured ranges'
                    )
                blobs.setdefault(_bytes(key), []).append((start, result))
        elif method in ('set_members', 'set_members_by_prefix', 'zrevrangebylex'):
            members.update((key, member) for member in result)
            if method == 'set_members':
                allowed.append(('ZRANGEBYLEX', key, '-', '+'))
            if method == 'set_members_by_prefix' and _bytes(key) == b'p2m':
                prefix = args[1] if len(args) > 1 else kwargs['prefix']
                allowed.append(_prefix_read(key, _legacy_prefix(prefix)))
        elif method in ('hmget', 'hgetall'):
            fields = (
                zip(command[2:], result, strict=True)
                if method == 'hmget'
                else result.items()
            )
            if method == 'hgetall':
                whole_hashes[key] = result
            for field, value in fields:
                field = field.decode() if isinstance(field, bytes) else field
                pair = (key, field)
                if pair in hashes and hashes[pair] != value:
                    raise ValueError('Inconsistent captured hash fields')
                hashes[pair] = value
    for key, result in whole_hashes.items():
        if {
            _bytes(field): value
            for (hash_key, field), value in hashes.items()
            if hash_key == key and value is not None
        } != result:
            raise ValueError('Inconsistent captured whole hashes')
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            'PRAGMA journal_mode=WAL;PRAGMA synchronous=NORMAL;'
            'CREATE TABLE data(key BLOB PRIMARY KEY,value BLOB NOT NULL);'
            'CREATE TABLE set_members(set_key TEXT,member BLOB,PRIMARY KEY(set_key,member));'
            'CREATE TABLE hash_values(hash_key TEXT,field TEXT,value BLOB,'
            'PRIMARY KEY(hash_key,field));'
        )
        db.executemany('INSERT INTO set_members VALUES(?,?)', sorted(members))
        db.executemany(
            'INSERT INTO hash_values VALUES(?,?,?)',
            ((*pair, value) for pair, value in hashes.items() if value is not None),
        )
        for key, spans in blobs.items():
            length = max(start + len(data) for start, data in spans)
            rowid = db.execute(
                'INSERT INTO data VALUES(?,zeroblob(?))', (key, length)
            ).lastrowid
            if not length:
                continue
            with db.blobopen('data', 'value', rowid) as blob:
                end = 0
                for start, data in sorted(spans):
                    overlap = max(0, min(len(data), end - start))
                    blob.seek(start)
                    if blob.read(overlap) != data[:overlap]:
                        raise ValueError('Inconsistent overlapping captured data')
                    blob.seek(start)
                    blob.write(data)
                    end = max(end, start + len(data))
    return allowed


class NativeReadMetrics:
    def __init__(self, connection, *, snapshot=None):
        self.database_connection = connection
        self.versions = snapshot.versions() if snapshot else None

    def reset_metrics(self):
        self.database_connection.stats(reset=True)

    def metrics(self):
        result = self.database_connection.stats()
        result['transport_seconds'] = result['io_nanoseconds'] / 1e9
        result['payload_bytes'] = result['received_bytes']
        return result

    def fingerprint(self):
        return (
            _digest(sorted(self.versions.items()))
            if self.versions is not None
            else None
        )


class SQLiteReplay:
    def __init__(self, snapshot):
        self.snapshot = snapshot

    def __enter__(self):
        from pynto import _native
        from pynto.connection import SQLiteConnection

        with ExitStack() as cleanup:
            directory = cleanup.enter_context(
                tempfile.TemporaryDirectory(prefix='pynto-replay-')
            )
            path = Path(directory, 'reads.sqlite3')
            allowed = _seed_sqlite(self.snapshot, path)
            self.native = hasattr(_native, 'SQLiteStore')
            raw = SQLiteConnection(
                path,
                **(
                    {'read_only': True, 'allowed_reads': allowed} if self.native else {}
                ),
            )
            cleanup.callback(raw.close)
            for method, args, kwargs, expected in self.snapshot.reads():
                if method == 'get_range':
                    batch = raw.batch()
                    batch.get_range(*args, **kwargs)
                    actual = batch.execute()[0]
                else:
                    actual = getattr(raw, method)(*args, **kwargs)
                if actual != expected:
                    raise ValueError(
                        f'SQLite seed does not reproduce captured {method}'
                    )
            if self.native:
                self.database_connection = raw
                self.metrics = NativeReadMetrics(raw, snapshot=self.snapshot)
            else:
                self.database_connection = ReadOnlyConnection(raw, guard=self.snapshot)
                self.metrics = self.database_connection
            self._cleanup = cleanup.pop_all()
        return self

    def __exit__(self, *exc):
        self._cleanup.close()


def native_redis_metrics(original):
    from pynto.connection import RedisConnection

    if getattr(original, 'transport', None) != 'native-hiredis':
        raise ValueError('--native-redis requires a native hiredis connection')
    names = {
        'host',
        'port',
        'path',
        'username',
        'password',
        'db',
        'socket_connect_timeout',
        'socket_timeout',
        'client_name',
        'socket_keepalive',
    }
    settings = {
        key: value
        for key, value in original._pool.connection_kwargs.items()
        if key in names
    }
    connection = RedisConnection(
        **settings, max_connections=original._pool.max_connections, read_only=True
    )
    return NativeReadMetrics(connection)


def process_memory() -> dict[str, int | None]:
    if os.name == 'nt':
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ('cb', wintypes.DWORD),
                ('faults', wintypes.DWORD),
                *(
                    (name, ctypes.c_size_t)
                    for name in (
                        'peak_rss',
                        'rss',
                        'peak_paged',
                        'paged',
                        'peak_nonpaged',
                        'nonpaged',
                        'pagefile',
                        'peak_pagefile',
                        'private',
                    )
                ),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        query = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        query.restype = wintypes.BOOL
        if not query(wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {'rss_bytes': counters.rss, 'peak_rss_bytes': counters.peak_rss}
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        'rss_bytes': None,
        'peak_rss_bytes': peak if sys.platform == 'darwin' else peak * 1024,
    }
