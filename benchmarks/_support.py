from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import pickle
import sys
import time
from collections import Counter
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

    @staticmethod
    def key(method, args, kwargs):
        return _digest((method, _encode(args), _encode(kwargs)))

    def record(self, method, args, kwargs, result) -> None:
        key = self.key(method, args, kwargs)
        encoded = _encode(result)
        if key in self.responses and self.responses[key] != encoded:
            raise RuntimeError('Database responses changed during read capture')
        self.responses[key] = encoded

    def read(self, method, args, kwargs):
        key = self.key(method, args, kwargs)
        if key not in self.responses:
            raise KeyError(f'No captured response for {method} ({key})')
        return _decode(self.responses[key])

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {'format': 1, 'responses': self.responses},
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
            or document.get('format') != 1
            or not isinstance(document.get('responses'), dict)
        ):
            raise ValueError('Unsupported captured-read format')
        result = cls()
        result.responses = document['responses']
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

    def __init__(self, connection, *, snapshot: ReadSnapshot | None = None):
        self.connection = connection
        self.snapshot = snapshot
        self.versions: dict[str, str] = {}
        self.reset_metrics()

    def reset_metrics(self) -> None:
        self.commands: Counter[str] = Counter()
        self.transport_seconds = 0.0
        self.payload_bytes = 0

    def record(self, method, args, kwargs, result) -> None:
        self.commands[method] += 1
        self.payload_bytes += _payload_bytes(result)
        if self.snapshot is not None:
            self.snapshot.record(method, args, kwargs, result)
        if method == 'get_range':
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
            started = time.perf_counter()
            result = method(*args, **kwargs)
            self.transport_seconds += time.perf_counter() - started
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
        if name not in ('get_range', 'hmget', 'zrevrangebylex'):
            raise RuntimeError(f'Benchmark batch does not permit {name!r}')
        method = getattr(self.batch, name)

        def enqueue(*args, **kwargs):
            result = method(*args, **kwargs)
            self.operations.append((name, args, kwargs))
            return self if result is self.batch else result

        return enqueue

    def execute(self):
        started = time.perf_counter()
        result = self.batch.execute()
        self.connection.transport_seconds += time.perf_counter() - started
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
        if name not in ('get_range', 'hmget', 'zrevrangebylex'):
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
