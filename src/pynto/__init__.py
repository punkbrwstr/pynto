from typing import Any

from .vocabulary import vocab
from .base import Word, Column, toggle_debug
from .periods import Range, Periodicity, datelike
from .database import (
    Db,
    SyncResult,
    copy_data,
    copy_redis_to_sqlite,
    copy_sqlite_to_redis,
    get_client,
    metadata_cache,
    sync_data,
    sync_redis_to_sqlite,
    sync_sqlite_to_redis,
)
from .database import use_redis as _database_use_redis
from .database import use_sqlite as _database_use_sqlite
from .message_bus import MessageBus, get_message_bus, use_redis_message_bus
from . import _engine as _engine

db = get_client()


def use_redis(**kwargs: Any) -> Db:
    global db
    db = _database_use_redis(**kwargs)
    return db


def use_sqlite(**kwargs: Any) -> Db:
    global db
    db = _database_use_sqlite(**kwargs)
    return db


class _Definer:
    def __setitem__(self, name: str, word: Word) -> None:
        vocab[name] = ('Ad-hoc', name, lambda n, v, w=word: Word(n, v) + w)


define = _Definer()


def now():
    return Periodicity.B.current()[-1]


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(vocab.keys()))


def __getattr__(name: str) -> Any:
    if not name.startswith('__'):
        word = vocab.resolve(name)
        if word:
            return word
    if name not in globals():
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    return globals()[name]


__all__ = [
    'Word',
    'Column',
    'resolve',
    'toggle_debug',
    'vocab',
    'Range',
    'Periodicity',
    'datelike',
    'get_client',
    'metadata_cache',
    'db',
    'use_redis',
    'use_sqlite',
    'SyncResult',
    'copy_data',
    'copy_redis_to_sqlite',
    'copy_sqlite_to_redis',
    'sync_data',
    'sync_redis_to_sqlite',
    'sync_sqlite_to_redis',
    'MessageBus',
    'get_message_bus',
    'use_redis_message_bus',
    'define',
    'now',
]
