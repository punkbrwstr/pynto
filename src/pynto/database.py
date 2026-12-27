from __future__ import annotations

import datetime
import logging
import os
import re
import struct
import uuid
from collections.abc import Buffer, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from operator import attrgetter
from typing import Any

import numpy as np
import pandas as pd

from . import _native
from ._kernels import handle_errors
from .connection import (
    Batch,
    Connection,
    RedisConnection,
    SQLiteConnection,
    _native_call,
    _native_store,
    _prefix_command,
)
from .periods import Periodicity, Range

INDEX = 'p2m'
DATA_PREFIX = 'p2d:'.encode()
KEY_LENGTH = 96
COL_HEADER_LENGTH = 64
ROW_HEADER_LENGTH = 64

METADATA_FORMAT = f'<{KEY_LENGTH}s{COL_HEADER_LENGTH}s{ROW_HEADER_LENGTH}sLllccdd16s'
OLD_METADATA_FORMAT = '<256s128s128sLllccdd16s'
METADATA_SIZE = struct.calcsize(METADATA_FORMAT)
OLD_METADATA_SIZE = struct.calcsize(OLD_METADATA_FORMAT)
COPY_BATCH_SIZE = 100
logger = logging.getLogger(__name__)

_CLIENT: Db | None = None


type _MetadataCache = dict[tuple[Db, str], list[Metadata]]
_metadata_caches: ContextVar[tuple[_MetadataCache, ...]] = ContextVar(
    'pynto_metadata_caches', default=()
)


@contextmanager
def metadata_cache() -> Iterator[None]:
    """Reuse saved column metadata for a short read operation, never the values."""
    token = _metadata_caches.set((*_metadata_caches.get(), {}))
    try:
        yield
    finally:
        _metadata_caches.reset(token)


def _invalidate_metadata() -> None:
    # A write in a nested scope must also invalidate its enclosing scopes.
    for cache in _metadata_caches.get():
        cache.clear()


def get_client() -> Db:
    global _CLIENT
    # if not '_CLIENT' in globals():
    if _CLIENT is None:
        database = os.environ.get('PYNTO_DATABASE', '').lower()
        if database not in ('', 'redis', 'sqlite'):
            raise ValueError(
                f'Unsupported PYNTO_DATABASE={database!r}; use redis or sqlite. '
                'S3 and DynamoDB support has been removed.'
            )
        if database == 'redis':
            _CLIENT = Db(**_redis_kwargs_from_env())
        elif database == 'sqlite':
            _CLIENT = Db(connection=SQLiteConnection())
        elif _has_redis_env():
            _CLIENT = Db(**_redis_kwargs_from_env())
        elif _has_sqlite_env():
            _CLIENT = Db(connection=SQLiteConnection())
        else:
            _CLIENT = Db(**_redis_kwargs_from_env())
    return _CLIENT


def set_client(connection: Connection) -> Db:
    global _CLIENT
    _CLIENT = Db(connection=connection)
    return _CLIENT


def use_redis(**kwargs: Any) -> Db:
    args = _redis_kwargs_from_env()
    args.update(kwargs)
    return set_client(RedisConnection(**args))


def use_sqlite(**kwargs: Any) -> Db:
    return set_client(SQLiteConnection(**kwargs))


def copy_data(
    source: Db | Connection,
    destination: Db | Connection,
    clear: bool = False,
    auxiliary_prefix: str | None = None,
) -> None:
    _copy_data(_as_db(source), _as_db(destination), clear, auxiliary_prefix)


def sync_data(
    source: Db | Connection,
    destination: Db | Connection,
    clear: bool = False,
    auxiliary_prefix: str | None = None,
) -> SyncResult:
    return _sync_data(_as_db(source), _as_db(destination), clear, auxiliary_prefix)


def copy_redis_to_sqlite(
    clear: bool = False, auxiliary_prefix: str | None = None
) -> None:
    logger.info('Copying pynto data from Redis to SQLite')
    with (
        closing(RedisConnection(**_redis_kwargs_from_env())) as source,
        closing(SQLiteConnection()) as destination,
    ):
        copy_data(source, destination, clear, auxiliary_prefix)


def sync_redis_to_sqlite(
    clear: bool = False, auxiliary_prefix: str | None = None
) -> SyncResult:
    logger.info('Syncing pynto data from Redis to SQLite')
    with (
        closing(RedisConnection(**_redis_kwargs_from_env())) as source,
        closing(SQLiteConnection()) as destination,
    ):
        return sync_data(source, destination, clear, auxiliary_prefix)


def copy_sqlite_to_redis(
    clear: bool = False, auxiliary_prefix: str | None = None
) -> None:
    logger.info('Copying pynto data from SQLite to Redis')
    with (
        closing(SQLiteConnection()) as source,
        closing(RedisConnection(**_redis_kwargs_from_env())) as destination,
    ):
        copy_data(source, destination, clear, auxiliary_prefix)


def sync_sqlite_to_redis(
    clear: bool = False, auxiliary_prefix: str | None = None
) -> SyncResult:
    logger.info('Syncing pynto data from SQLite to Redis')
    with (
        closing(SQLiteConnection()) as source,
        closing(RedisConnection(**_redis_kwargs_from_env())) as destination,
    ):
        return sync_data(source, destination, clear, auxiliary_prefix)


def migrate_redis_metadata() -> int:
    connection = RedisConnection(**_redis_kwargs_from_env())
    migrated = 0
    batch = connection.batch()
    for packed in connection.set_members(INDEX):
        if len(packed) == METADATA_SIZE:
            continue
        md = Metadata.unpack(packed)
        repacked = md.pack(keep_timestamp=True)
        batch.remove_set_members(INDEX, packed)
        batch.add_set_members(INDEX, [repacked])
        migrated += 1
        if migrated % COPY_BATCH_SIZE == 0:
            batch.execute()
            batch = connection.batch()
    if migrated:
        batch.execute()
    return migrated


@dataclass
class SyncResult:
    frames_seen: int = 0
    frames_copied: int = 0
    series_seen: int = 0
    series_copied: int = 0
    series_appended: int = 0
    series_current: int = 0
    series_skipped_older: int = 0


type _TransferPlan = tuple[
    Metadata,
    int,
    int,
    bytes,
    int,
    list[tuple[bytes | None, Buffer]],
    Buffer,
    bool,
]


def _copy_data(
    source: Db,
    destination: Db,
    clear: bool = False,
    auxiliary_prefix: str | None = None,
) -> None:
    _invalidate_metadata()
    if clear:
        if _same_database(source.connection, destination.connection):
            raise ValueError('Cannot clear the source connection during a copy')
        logger.info('Clearing destination pynto data')
        destination.delete_all()
        logger.info('Destination cleared')
    if auxiliary_prefix is not None:
        _copy_auxiliary_data(
            source.connection, destination.connection, auxiliary_prefix
        )
    keys = source.keys()
    total = len(keys)
    copied_keys: set[bytes] = set()
    obsolete_keys: set[bytes] = set()
    logger.info('Found %s source frames to copy', total)
    for count, key in enumerate(keys, start=1):
        records = _get_metadata_with_packed(source, key)
        saved: dict[tuple[str, str], list[tuple[Metadata, Buffer]]] = {}
        for md, packed in destination._metadata_records(key):
            saved.setdefault((md.col_header, md.row_header), []).append((md, packed))
        plans = [
            _copy_plan(md, packed, saved.get((md.col_header, md.row_header), []))
            for md, packed in records
        ]
        for plan in plans:
            copied_keys.add(plan[3])
            for index, (data_key, old) in enumerate(plan[5]):
                if data_key is not None:
                    obsolete_keys.add(data_key)
                    plan[5][index] = None, old
        _transfer_columns(source, destination, plans)
        logger.info(
            'Copied %s/%s: %s (%s stored columns)',
            count,
            total,
            key,
            len(records),
        )
    # A later frame or batch must not delete an earlier frame's copied UUID.
    removed_keys = sorted(obsolete_keys - copied_keys)
    for offset in range(0, len(removed_keys), COPY_BATCH_SIZE):
        batch = destination.connection.batch()
        for data_key in removed_keys[offset : offset + COPY_BATCH_SIZE]:
            batch.delete(data_key)
        batch.execute()
    logger.info('Copy complete: %s source frames copied', total)


def _sync_data(
    source: Db,
    destination: Db,
    clear: bool = False,
    auxiliary_prefix: str | None = None,
) -> SyncResult:
    _invalidate_metadata()
    if clear:
        if _same_database(source.connection, destination.connection):
            raise ValueError('Cannot clear the source connection during a sync')
        logger.info('Clearing destination pynto data')
        destination.delete_all()
        logger.info('Destination cleared')
    if auxiliary_prefix is not None:
        _copy_auxiliary_data(
            source.connection, destination.connection, auxiliary_prefix
        )
    keys = source.keys()
    total = len(keys)
    result = SyncResult(frames_seen=total)
    logger.info('Found %s source frames to sync', total)
    for count, key in enumerate(keys, start=1):
        _sync_frame(source, destination, key, count, total, result)
    logger.info(
        'Sync complete: %s frames seen, %s frames copied, %s series copied, '
        '%s series appended, %s series already current',
        result.frames_seen,
        result.frames_copied,
        result.series_copied,
        result.series_appended,
        result.series_current,
    )
    return result


def _sync_frame(
    source: Db,
    destination: Db,
    key: str,
    count: int,
    total: int,
    result: SyncResult,
) -> None:
    source_records = _get_metadata_with_packed(source, key)
    result.series_seen += len(source_records)
    try:
        destination_mds = _get_metadata_with_packed(destination, key)
    except KeyError:
        _transfer_columns(
            source,
            destination,
            [_copy_plan(md, packed, []) for md, packed in source_records],
        )
        result.frames_copied += 1
        result.series_copied += len(source_records)
        logger.info(
            'Synced %s/%s: copied new frame %s (%s stored columns)',
            count,
            total,
            key,
            len(source_records),
        )
        return

    destination_by_header = {
        (md.col_header, md.row_header): (md, packed) for md, packed in destination_mds
    }
    copied = 0
    appended = 0
    current = 0
    skipped_older = 0
    plans = []
    updates = []
    for source_md, source_packed in source_records:
        series_key = _metadata_key(source_md)
        destination_md = destination_by_header.get(
            (source_md.col_header, source_md.row_header)
        )
        if destination_md is None:
            plans.append(_copy_plan(source_md, source_packed, []))
            copied += 1
            result.series_copied += 1
            logger.info(
                'Copied new series %s (%s rows)',
                series_key,
                source_md.stop - source_md.start,
            )
            continue

        destination_metadata, destination_packed = destination_md
        _check_sync_compatible(source_md, destination_metadata, series_key)
        if source_md.start < destination_metadata.start:
            skipped_older += 1
            result.series_skipped_older += 1
            logger.info(
                'Skipped older source data for %s: source start %s, '
                'destination start %s',
                series_key,
                source_md.start,
                destination_metadata.start,
            )
        if source_md.stop <= destination_metadata.stop:
            current += 1
            result.series_current += 1
            continue
        if source_md.start > destination_metadata.stop:
            raise ValueError(
                f'Cannot sync {series_key}: source starts at {source_md.start}, '
                f'destination stops at {destination_metadata.stop}'
            )
        append_rows = source_md.stop - destination_metadata.stop
        plans.append(_append_plan(source_md, destination_metadata, destination_packed))
        updates.append((destination_metadata, source_md.stop))
        appended += 1
        result.series_appended += 1
        logger.info(
            'Appended %s rows to %s',
            append_rows,
            series_key,
        )

    _transfer_columns(source, destination, plans)
    for metadata, stop in updates:
        metadata.stop = stop
    logger.info(
        'Synced %s/%s: %s (%s copied, %s appended, %s current, %s older skipped)',
        count,
        total,
        key,
        copied,
        appended,
        current,
        skipped_older,
    )


def _get_metadata_with_packed(db: Db, key: str) -> list[tuple[Metadata, Buffer]]:
    result = db._metadata_records(key)
    if not result:
        raise KeyError(f"Db key '{key}' not found")
    result.sort(key=lambda item: item[0].ordinal)
    return result


def _copy_plan(
    metadata: Metadata, packed: Buffer, saved: list[tuple[Metadata, Buffer]]
) -> _TransferPlan:
    key = metadata.data_key
    return (
        metadata,
        metadata.start,
        metadata.stop,
        key,
        0,
        [(md.data_key if md.data_key != key else None, old) for md, old in saved],
        packed,
        True,
    )


def _append_plan(
    source_md: Metadata,
    destination_md: Metadata,
    destination_packed: Buffer,
) -> _TransferPlan:
    packed = bytearray(destination_packed)
    if len(packed) not in (METADATA_SIZE, OLD_METADATA_SIZE):
        raise ValueError('Invalid packed metadata during sync')
    base = 224 if len(packed) == METADATA_SIZE else 512
    struct.pack_into('<l', packed, base + 8, source_md.stop)
    struct.pack_into(
        '<d', packed, base + 22, datetime.datetime.now(datetime.UTC).timestamp()
    )
    return (
        source_md,
        destination_md.stop,
        source_md.stop,
        destination_md.data_key,
        (destination_md.stop - destination_md.start) * destination_md.type_.length,
        [(None, destination_packed)],
        bytes(packed),
        False,
    )


def _transfer_columns(source: Db, destination: Db, plans: list[_TransferPlan]) -> None:
    source_store = _native_store(source.connection, ('get', 'batch'))
    destination_store = _native_store(destination.connection, ('batch',))
    for offset in range(0, len(plans), COPY_BATCH_SIZE):
        group = plans[offset : offset + COPY_BATCH_SIZE]
        if source_store is not None and destination_store is not None:
            _native_call(
                destination.connection,
                _native.transfer_columns,
                source_store,
                destination_store,
                group,
            )
        else:
            _transfer_columns_compatibility(source, destination, group)


def _transfer_columns_compatibility(
    source: Db, destination: Db, plans: list[_TransferPlan]
) -> None:
    payloads = []
    for md, first, last, _, _, _, _, whole in plans:
        if whole:
            data = source.connection.get(md.data_key)
        else:
            batch = source.connection.batch()
            batch.get_range(
                md.data_key,
                (first - md.start) * md.type_.length,
                (last - md.start) * md.type_.length - 1,
            )
            data = batch.execute()[0]
        expected = (last - first) * md.type_.length
        actual = 0 if data is None else memoryview(data).nbytes
        if actual != expected or (data is None and expected):
            raise ValueError(
                f'Truncated or corrupt saved column: expected {expected} bytes, '
                f'received {actual}'
            )
        payloads.append(data)
    batch = destination.connection.batch()
    for _, _, _, _, _, removed, _, _ in plans:
        for key, packed in removed:
            if key is not None:
                batch.delete(key)
            batch.remove_set_members(INDEX, bytes(packed))
    for plan, data in zip(plans, payloads, strict=True):
        _, _, _, key, offset, _, packed, whole = plan
        if whole:
            if data is None:
                batch.delete(key)
            elif (setter := getattr(batch, 'set', None)) is not None:
                setter(key, data)
            else:
                batch.delete(key)
                batch.set_range(key, 0, data)
        else:
            batch.set_range(key, offset, data)
        batch.add_set_members(INDEX, [bytes(packed)])
    batch.execute()


def _metadata_key(md: Metadata) -> str:
    if not md.col_header:
        return md.key
    key = f'{md.key}#{md.col_header}'
    if md.row_header:
        key += f'${md.row_header}'
    return key


def _check_sync_compatible(
    source_md: Metadata, destination_md: Metadata, key: str
) -> None:
    if source_md.periodicity != destination_md.periodicity:
        raise ValueError(
            f'Cannot sync {key}: source periodicity {source_md.periodicity} '
            f'does not match destination periodicity {destination_md.periodicity}'
        )
    if source_md.type_ != destination_md.type_:
        raise ValueError(
            f'Cannot sync {key}: source type {source_md.type_} '
            f'does not match destination type {destination_md.type_}'
        )


def _copy_auxiliary_data(
    source: Connection, destination: Connection, prefix: str
) -> None:
    source_store = _native_store(
        source, ('hash_keys', 'lex_set_keys', 'hgetall', 'set_members')
    )
    destination_store = _native_store(destination, ('hmset', 'zadd'))
    for kind in ('hash', 'zset'):
        keys = _auxiliary_keys(source, prefix, kind)
        if kind == 'zset':
            keys = [key for key in keys if key not in (INDEX, INDEX.encode())]
        logger.info(
            'Found %s source %s keys with prefix %r to copy', len(keys), kind, prefix
        )
        for offset in range(0, len(keys), COPY_BATCH_SIZE):
            group = keys[offset : offset + COPY_BATCH_SIZE]
            if source_store is not None and destination_store is not None:
                _native_call(
                    destination,
                    _native.transfer_keys,
                    source_store,
                    destination_store,
                    group,
                    kind == 'hash',
                )
            else:
                for key in group:
                    if kind == 'hash':
                        mapping = source.hgetall(key)
                        if mapping:
                            destination.hmset(key, mapping)
                    else:
                        members = source.set_members(key)
                        if members:
                            destination.zadd(key, dict.fromkeys(members, 0.0))
            logger.info(
                'Copied auxiliary %s keys %s/%s',
                kind,
                offset + len(group),
                len(keys),
            )


def _auxiliary_keys(
    connection: Connection, prefix: str, kind: str
) -> list[str | bytes]:
    method = 'hash_keys' if kind == 'hash' else 'lex_set_keys'
    store = _native_store(connection, (method,))
    keys: list[str | bytes] = []
    if store is None:
        keys.extend(
            connection.hash_keys(prefix)
            if kind == 'hash'
            else connection.lex_set_keys(prefix)
        )
        return keys
    if isinstance(store, _native.SQLiteStore):
        command = 'PYNTO.HASHKEYS' if kind == 'hash' else 'PYNTO.LEXKEYS'
        keys.extend(_native_call(connection, store.execute, [(command, prefix)])[0])
        return keys
    pattern = (
        ''.join('\\' + char if char in '*?[]\\' else char for char in prefix) + '*'
    )
    cursor = 0
    while True:
        next_cursor, found = _native_call(
            connection,
            store.execute,
            [('SCAN', cursor, 'MATCH', pattern, 'TYPE', kind, 'COUNT', 1000)],
        )[0]
        keys.extend(found)
        cursor = int(next_cursor)
        if not cursor:
            return list(dict.fromkeys(keys))


def _as_db(database: Db | Connection) -> Db:
    if isinstance(database, Db):
        return database
    return Db(connection=database)


def _same_database(source: Connection, destination: Connection) -> bool:
    if source is destination:
        return True
    source_store, destination_store = _native_store(source), _native_store(destination)
    if source_store is not None and source_store is destination_store:
        return True
    if isinstance(source, SQLiteConnection) and isinstance(
        destination, SQLiteConnection
    ):
        return (
            str(source.path) != ':memory:'
            and str(destination.path) != ':memory:'
            and source.path.resolve() == destination.path.resolve()
        )
    if isinstance(source, RedisConnection) and isinstance(destination, RedisConnection):
        endpoints = []
        for connection in (source, destination):
            settings = connection._pool.connection_kwargs
            endpoint: tuple[object, ...]
            if settings.get('path'):
                endpoint = ('socket', os.path.realpath(os.fsdecode(settings['path'])))
            else:
                endpoint = (
                    'tcp',
                    os.fsdecode(settings.get('host') or 'localhost').casefold(),
                    int(settings.get('port') or 6379),
                )
            endpoints.append((*endpoint, int(settings.get('db') or 0)))
        return endpoints[0] == endpoints[1]
    return False


def _has_redis_env() -> bool:
    return any(
        name in os.environ
        for name in (
            'PYNTO_REDIS_PASSWORD',
            'PYNTO_REDIS_PATH',
            'PYNTO_REDIS_HOST',
            'PYNTO_REDIS_PORT',
        )
    )


def _has_sqlite_env() -> bool:
    return 'PYNTO_SQLITE_PATH' in os.environ


def _redis_kwargs_from_env() -> dict[str, Any]:
    args: dict[str, Any] = {}
    if 'PYNTO_REDIS_PASSWORD' in os.environ:
        args['password'] = os.environ['PYNTO_REDIS_PASSWORD']
    if 'PYNTO_REDIS_PATH' in os.environ:
        args['path'] = os.environ['PYNTO_REDIS_PATH']
    else:
        if 'PYNTO_REDIS_HOST' in os.environ:
            args['host'] = os.environ['PYNTO_REDIS_HOST']
        if 'PYNTO_REDIS_PORT' in os.environ:
            args['port'] = os.environ['PYNTO_REDIS_PORT']
    return args


def _trim_values(series: pd.Series) -> pd.Series:
    if series.values.dtype.kind == 'f':
        nz = (~np.isnan(series.to_numpy())).nonzero()[0]
        if len(nz) != 0:
            series = series.iloc[nz.min() : nz.max() + 1]
    return series


def _check_dups(index: np.ndarray, type_: str = 'column') -> np.ndarray:
    unq, unq_cnt = np.unique(index, return_counts=True)
    if len(unq) != len(index):
        dups = unq[unq_cnt > 1].tolist()
        raise ValueError(
            f'Duplicate {type_} name{"s: " + str(dups) if len(dups) > 1 else ": " + str(dups[0])}'
        )
    return index


def _assignment_series(
    pandas: pd.Series | pd.DataFrame, column: str | None, row: str | None
) -> list[tuple[str, str, pd.Series]]:
    assert column is None or isinstance(pandas, pd.Series) or pandas.shape[1] == 1, (
        'Can only assign one column to a specific column key'
    )
    if isinstance(pandas, pd.Series):
        return [(column or pandas.name or '', row or '', pandas)]  # type: ignore[list-item]
    columns = _check_dups(pandas.columns.values)
    if not isinstance(pandas.index, pd.MultiIndex):
        return [
            (column or str(header), '', series) for header, series in pandas.items()
        ]
    assert len(pandas.index.levels) == 2, 'Too many axes.'
    rows = _check_dups(
        np.array(list(pandas.index.get_level_values(1).unique())), 'Rows'
    )
    index = pandas.index.remove_unused_levels().levels[0]
    flat = pandas.values.reshape(len(index), len(columns) * len(rows))
    return [
        (str(col), str(row), pd.Series(flat[:, i], index=index))
        for i, (row, col) in enumerate(
            zip(np.repeat(rows, len(columns)), np.tile(columns, len(rows)))
        )
    ]


@dataclass
class DataTypeMixin:
    dtype: str
    pad_value: Any
    length: int


class DataType(DataTypeMixin, Enum):
    F = '<f8', np.nan, 8
    N = '<i8', 0, 8
    B = '|b1', False, 1

    def __str__(self):
        return self.name

    @classmethod
    def from_dtype(cls, code: str) -> DataType:
        for p in cls:
            if p.dtype == code:
                return p
        raise ValueError(f'Unsupported dtype: "{code}"')


@dataclass
class Metadata(Range):
    type_: DataType
    key: str
    ordinal: int
    col_header: str
    row_header: str
    id_: uuid.UUID = field(default_factory=uuid.uuid4)
    create_timestamp: datetime.datetime = field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC)
    )
    update_timestamp: datetime.datetime = field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC)
    )

    @property
    def data_key(self):
        return DATA_PREFIX + self.id_.bytes

    def to_range(self) -> Range:
        return Range(self.start, self.stop, self.periodicity)

    def pack(self, keep_timestamp: bool = False) -> bytes:
        update = (
            self.update_timestamp.timestamp()
            if keep_timestamp
            else datetime.datetime.now(datetime.UTC).timestamp()
        )
        return _native.metadata_pack(
            self.key,
            self.col_header,
            self.row_header,
            self.ordinal,
            self.start,
            self.stop,
            self.periodicity.code,
            self.type_.name,
            self.create_timestamp.timestamp(),
            update,
            self.id_.bytes,
        )

    @staticmethod
    def _pack_string(value: str, length: int, name: str) -> bytes:
        encoded = value.encode()
        if len(encoded) > length:
            raise ValueError(
                f'Metadata {name} is too long: {len(encoded)} bytes > {length}'
            )
        return encoded

    @classmethod
    def unpack(cls, bytes_: bytes) -> Metadata:
        return cls._from_native(_native.metadata_unpack(bytes_))

    @classmethod
    def _from_native(
        cls, fields: tuple[str, str, str, int, int, int, str, str, float, float, bytes]
    ) -> Metadata:
        (
            key,
            col_header,
            row_header,
            ordinal,
            start,
            stop,
            per,
            typ,
            create,
            update,
            id_,
        ) = fields
        return cls(
            start,
            stop,
            Periodicity[per],
            DataType[typ],
            key,
            ordinal,
            col_header,
            row_header,
            uuid.UUID(bytes=id_),
            datetime.datetime.fromtimestamp(create),
            datetime.datetime.fromtimestamp(update),
        )


class Db:
    def __init__(self, *, connection: Connection | None = None, **kwargs: Any) -> None:
        self.connection: Connection = connection or RedisConnection(**kwargs)

    def split_key(self, key: str) -> tuple[str, str | None, str | None]:
        pattern = r'([^#]+)(?:#([^$]*))?(?:\$(.*))?'
        m = re.match(pattern, key)
        assert m is not None
        frame: str = m.group(1)
        column: str | None = m.group(2)
        row: str | None = m.group(3)
        return frame, column, row

    def make_safe(self, frame: str, column: str | None, row: str | None) -> str:
        key = struct.pack(f'<{KEY_LENGTH}s', frame.encode())
        if column:
            if column.endswith('*'):
                key += column[:-1].encode()
            else:
                key += struct.pack(f'<{COL_HEADER_LENGTH}s', column.encode())
                if row:
                    if row.endswith('*'):
                        key += row[:-1].encode()
                    else:
                        key += struct.pack(f'<{ROW_HEADER_LENGTH}s', row.encode())
        return key.decode()

    def get_metadata(self, key: str) -> list[Metadata]:
        return self.get_metadata_many([key])[0]

    def get_metadata_many(self, keys: Iterable[str]) -> list[list[Metadata]]:
        requested = list(keys)
        if (
            'get_metadata' in vars(self)
            or type(self).get_metadata is not _DB_NATIVE_HOOKS['get_metadata']
        ):
            return [self.get_metadata(key) for key in requested]
        connection = self.connection
        native = _native_store(connection, ('set_members_by_prefix',))
        if (
            native is not None
            and isinstance(connection, (RedisConnection, SQLiteConnection))
            and all(
                name not in vars(self)
                and getattr(type(self), name) is _DB_NATIVE_HOOKS[name]
                for name in ('split_key', 'make_safe')
            )
        ):
            return _read_metadata(self, connection, requested, allow_missing=False)
        packed_by_prefix: dict[str, list[bytes]] = {}
        result = []
        for key in requested:
            prefix = self.make_safe(*self.split_key(key))
            if prefix not in packed_by_prefix:
                packed_by_prefix[prefix] = self.connection.set_members_by_prefix(
                    INDEX, prefix
                )
            metadata = [Metadata.unpack(p) for p in packed_by_prefix[prefix]]
            if not metadata:
                raise KeyError(f"Db key '{key}' not found")
            metadata.sort(key=attrgetter('ordinal'))
            result.append(metadata)
        return result

    def _metadata_records(self, key: str) -> list[tuple[Metadata, Buffer]]:
        connection = self.connection
        native = _native_store(connection, ('set_members_by_prefix',))
        if (
            native is not None
            and isinstance(connection, (RedisConnection, SQLiteConnection))
            and all(
                name not in vars(self)
                and getattr(type(self), name) is _DB_NATIVE_HOOKS[name]
                for name in ('split_key', 'make_safe')
            )
        ):
            prefixes, queries, responses = _native_metadata_query(connection, [key])
            return _native.metadata_select(
                [key], queries, prefixes, responses, Metadata._from_native, True, True
            )[0]
        prefix = self.make_safe(*self.split_key(key))
        return [
            (Metadata.unpack(packed), packed)
            for packed in connection.set_members_by_prefix(INDEX, prefix)
        ]

    def columns(self, key: str) -> list[str]:
        return list(dict.fromkeys([md.col_header for md in self.get_metadata(key)]))

    def keys(self, prefix: str | None = None) -> list[str]:
        return _native.metadata_index(_index_members(self.connection, prefix), False)

    def all_series(self) -> dict[str, list[tuple[str, str]]]:
        return _native.metadata_index(_index_members(self.connection), True)

    def diags(self, key: str) -> pd.DataFrame:
        cols = []
        for header in self.columns(key):
            col = self[f'{key}#{header}${header}']
            col.index = col.index.droplevel(1)
            cols.append(col)
        return pd.concat(cols, axis=1)

    def delete_all(self) -> None:
        _invalidate_metadata()
        if self.connection.clear():
            return
        packed_members = self.connection.set_members(INDEX)
        total = len(packed_members)
        batch = self.connection.batch()
        for count, packed in enumerate(packed_members, start=1):
            batch.delete(Metadata.unpack(packed).data_key)
            batch.remove_set_members(INDEX, packed)
            if count % COPY_BATCH_SIZE == 0:
                batch.execute()
                logger.info('Cleared %s/%s pynto series', count, total)
                batch = self.connection.batch()
        batch.execute()
        if total:
            logger.info('Cleared %s/%s pynto series', total, total)

    def __setitem__(
        self, key: str | tuple[str, bool], pandas: pd.Series | pd.DataFrame
    ) -> None:
        _invalidate_metadata()
        overwrite = False
        if isinstance(key, tuple):
            if (
                len(key) != 2
                or not isinstance(key[0], str)
                or not isinstance(key[1], bool)
            ):
                raise TypeError('Assignment key tuple must contain a string and bool')
            key, overwrite = key
        frame, column, row = self.split_key(key)
        series = _assignment_series(pandas, column, row)
        records = self._metadata_records(key)
        connection = self.connection
        native = _native_store(connection, ('batch', 'get', 'set_members_by_prefix'))
        if native is not None:
            normalized = []
            for col, row, s in series:
                assert not isinstance(s.dtype, pd.api.extensions.ExtensionDtype)
                if not isinstance(s.index, pd.DatetimeIndex):
                    raise TypeError('Expected a DatetimeIndex for stored series')
                type_ = DataType.from_dtype(s.dtype.newbyteorder('<').str)
                normalized.append(
                    (col, row, Range.from_index(s.index), type_, s.to_numpy())
                )
            _native_call(
                connection,
                _native.write_columns,
                native,
                frame,
                normalized,
                records,
                overwrite,
                Metadata,
            )
            return
        saved = (
            {(md.col_header, md.row_header): (md, packed) for md, packed in records}
            if not overwrite
            else {}
        )
        batch = connection.batch()
        if overwrite:
            for md, packed in records:
                batch.delete(md.data_key)
                batch.remove_set_members(INDEX, bytes(packed))
        toadd, todel = [], []
        for col, row, s in series:
            assert not isinstance(s.dtype, pd.api.extensions.ExtensionDtype)
            type_ = DataType.from_dtype(s.dtype.newbyteorder('<').str)
            md_tuple = saved.get((col, row))
            if not md_tuple:
                s = _trim_values(s)
            range_ = Range.from_index(s.index)  # type: ignore[arg-type]
            data = s.to_numpy().astype(type_.dtype, copy=False).tobytes()
            if not md_tuple:
                data_offset = 0
                series_md = Metadata(
                    range_.start,
                    range_.stop,
                    range_.periodicity,
                    type_,
                    frame,
                    len(saved),
                    col,
                    row,
                )
                saved[(col, row)] = (series_md, b'')
                toadd.append(series_md)
            else:
                series_md, packed = md_tuple
                assert series_md.periodicity.code == range_.periodicity.code, (
                    f'Periodicity does match saved for {key}'
                )
                assert series_md.type_ == type_, f'Datatype does match saved for {key}'
                assert (
                    series_md.start <= range_.stop and series_md.stop >= range_.start
                ), f'Data not contiguous with saved for {key}'
                if series_md.start > range_.start:
                    if range_.stop < series_md.stop:
                        existing_start = (range_.stop - series_md.start) * type_.length
                        tail = connection.get(series_md.data_key)[existing_start:]
                        expected = (series_md.stop - range_.stop) * type_.length
                        if len(tail) != expected:
                            raise ValueError(
                                'Truncated or corrupt saved column during prepend'
                            )
                        data += tail
                    data_offset = 0
                    series_md.start = range_.start
                else:  # series_md.range_.stop <= range_.start
                    data_offset = range_.start - series_md.start
                series_md.stop = max(range_.stop, series_md.stop)
                toadd.append(series_md)
                todel.append(bytes(packed))
            batch.set_range(series_md.data_key, data_offset * type_.length, data)
        if todel:
            batch.remove_set_members(INDEX, *todel)
        if toadd:
            batch.add_set_members(INDEX, (m.pack() for m in toadd))
        batch.execute()

    def __delitem__(self, key: str) -> None:
        _invalidate_metadata()
        records = self._metadata_records(key)
        connection = self.connection
        native = _native_store(connection, ('batch', 'delete', 'set_members_by_prefix'))
        if native is not None:
            _native_call(connection, _native.delete_columns, native, records)
            return
        p = connection.batch()
        for metadata, packed in records:
            p.delete(metadata.data_key)
            p.remove_set_members(INDEX, bytes(packed))
        p.execute()

    def __getitem__(self, args: str | tuple[str, slice]) -> pd.DataFrame:
        if isinstance(args, str):
            key = args
            start, stop = None, None
        else:
            key = args[0]
            start, stop = args[1].start, args[1].stop
        mds = self.get_metadata(key)
        per = mds[0].periodicity
        if start is None:
            start = min([md.start for md in mds])
        elif not isinstance(start, int):
            start = per[start].start
        if stop is None:
            stop = max([md.stop for md in mds])
        elif not isinstance(stop, int):
            stop = per[stop].start
        connection = self.connection
        native = _native_source_store(self)
        if native is not None:
            owner, flags = _native_call(
                connection, _native.read_columns, native, mds, start, stop
            )
            handle_errors(flags, 'cast')
            ary = np.ndarray(
                (stop - start, len(mds)),
                dtype=np.dtype(mds[0].type_.dtype).newbyteorder('='),
                buffer=owner,
                order='F',
            )
        else:
            ary = np.full((stop - start, len(mds)), mds[0].type_.pad_value, order='F')
            p = connection.batch()
            offsets = [self._req(md, start, stop, p) for md in mds]
            for i, md, offset, bytes_ in zip(
                range(len(mds)), mds, offsets, p.execute()
            ):
                if len(bytes_) > 0:
                    data = np.frombuffer(bytes_, md.type_.dtype)
                    ary[offset : offset + len(data), i] = data
        cols = np.array([md.col_header for md in mds])
        index = Range(start, stop, per).to_index()
        if mds[0].row_header:
            columns: dict[str, None] = {}  # dict not set preserves order
            rows: dict[str, None] = {}
            for md in mds:
                rows[md.row_header] = None
                columns[md.col_header] = None
            row_index_list = list(rows.keys())
            row_index = pd.CategoricalIndex(
                row_index_list, categories=row_index_list, ordered=True
            )
            index = pd.MultiIndex.from_product([index, row_index])  # type: ignore[assignment]
            # index = pd.MultiIndex.from_product([index, list(rows.keys())])
            ary = ary.reshape(ary.shape[0] * len(rows), len(columns))
            cols = np.array(columns.keys())
        df = pd.DataFrame(ary, columns=cols, index=index, copy=False)
        return df

    def _req(self, saved: Metadata, start: int, stop: int, p: Batch) -> int:
        offset: int
        if start < saved.stop and stop > saved.start:
            offset = max(0, saved.start - start)
            start = max(start, saved.start)
            stop = min(stop, saved.stop)
            p.get_range(
                saved.data_key,
                (start - saved.start) * saved.type_.length,
                (stop - saved.start) * saved.type_.length - 1,
            )
        else:  # no overlap with saved
            offset = -1
            p.get_range(saved.data_key, -1, 0)
        return offset


_DB_NATIVE_HOOKS = {
    name: getattr(Db, name)
    for name in ('get_metadata', 'get_metadata_many', 'split_key', 'make_safe', '_req')
}


def _native_source_store(db: Db) -> _native.RedisStore | _native.SQLiteStore | None:
    if '_req' in vars(db) or type(db)._req is not _DB_NATIVE_HOOKS['_req']:
        return None
    return _native_store(db.connection, ('batch',))


def _native_metadata_query(
    connection: RedisConnection | SQLiteConnection, keys: list[str]
) -> tuple[list[bytes], list[tuple[bytes | None, bytes | None]], list[Any]]:
    prefixes, queries = _native.metadata_queries(keys)
    responses: list[Any] = []
    for offset in range(0, len(prefixes), 512):
        commands = [_prefix_command(INDEX, p) for p in prefixes[offset : offset + 512]]
        responses.extend(connection._execute(commands, views=True))
    return prefixes, queries, responses


def _index_members(
    connection: Connection, prefix: str | None = None
) -> Sequence[Buffer]:
    method = 'set_members_by_prefix' if prefix else 'set_members'
    if _native_store(connection, (method,)) is not None and isinstance(
        connection, (RedisConnection, SQLiteConnection)
    ):
        command = (
            _prefix_command(INDEX, prefix)
            if prefix
            else ('ZRANGEBYLEX', INDEX, '-', '+')
        )
        members: list[Buffer] = connection._execute([command], views=True)[0]
        return members
    return (
        connection.set_members_by_prefix(INDEX, prefix)
        if prefix
        else connection.set_members(INDEX)
    )


def _prefetch_metadata(db: Db, keys: list[str]) -> list[list[Metadata]] | None:
    if any(
        name in vars(db) or getattr(type(db), name) is not _DB_NATIVE_HOOKS[name]
        for name in ('get_metadata', 'get_metadata_many', 'split_key', 'make_safe')
    ):
        return None
    connection = db.connection
    if _native_store(connection, ('set_members_by_prefix',)) is None or not isinstance(
        connection, (RedisConnection, SQLiteConnection)
    ):
        return None
    return _read_metadata(db, connection, keys, allow_missing=True)


def _read_metadata(
    db: Db,
    connection: RedisConnection | SQLiteConnection,
    keys: list[str],
    *,
    allow_missing: bool,
) -> list[list[Metadata]]:
    scopes = _metadata_caches.get()
    cache = scopes[-1] if scopes else None
    missing = keys
    if cache is not None:
        missing = list(dict.fromkeys(key for key in keys if (db, key) not in cache))
    if cache is None or missing:
        prefixes, queries, responses = _native_metadata_query(connection, missing)
        results = _native.metadata_select(
            missing, queries, prefixes, responses, Metadata._from_native, False, allow_missing
        )
        if cache is None:
            return results
        for key, columns in zip(missing, results):
            if columns:
                cache[db, key] = columns
    return [list(cache.get((db, key), ())) for key in keys]
