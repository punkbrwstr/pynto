import datetime
from collections.abc import Buffer, Callable, Iterable
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import NDArray

from .base import Column, Word
from .periods import Periodicity, Range

storage_versions: dict[str, str]
type MetadataFields = tuple[str, str, str, int, int, int, str, str, float, float, bytes]
type MetadataQuery = tuple[bytes | None, bytes | None]
type TransferPlan = tuple[
    object, int, int, bytes, int, Iterable[tuple[bytes | None, Buffer]], Buffer, bool
]

def metadata_pack(
    key: str,
    column: str,
    row: str,
    ordinal: int,
    start: int,
    stop: int,
    periodicity: str,
    type_: str,
    created: float,
    updated: float,
    id_: bytes,
    /,
) -> bytes: ...
def metadata_unpack(data: Buffer, /) -> MetadataFields: ...
def read_columns(
    store: RedisStore | SQLiteStore,
    metadata: Iterable[object],
    start: int,
    stop: int,
    /,
) -> tuple[Buffer, int]: ...
def write_columns(
    store: RedisStore | SQLiteStore,
    frame: str,
    series: Iterable[tuple[str, str, Range, object, Buffer]],
    records: Iterable[tuple[object, Buffer]],
    overwrite: bool,
    factory: Callable[..., object],
    /,
) -> None: ...
def delete_columns(
    store: RedisStore | SQLiteStore,
    records: Iterable[tuple[object, Buffer]],
    /,
) -> None: ...
def transfer_column(
    source: RedisStore | SQLiteStore,
    destination: RedisStore | SQLiteStore,
    metadata: object,
    first: int,
    last: int,
    key: bytes,
    offset: int,
    remove: Buffer | None,
    packed: Buffer,
    /,
) -> None: ...
def transfer_columns(
    source: RedisStore | SQLiteStore,
    destination: RedisStore | SQLiteStore,
    plans: Iterable[TransferPlan],
    /,
) -> None: ...
def transfer_keys(
    source: RedisStore | SQLiteStore,
    destination: RedisStore | SQLiteStore,
    keys: Iterable[str | bytes],
    hashes: bool,
    /,
) -> None: ...
def metadata_queries(
    keys: Iterable[str], /
) -> tuple[list[bytes], list[MetadataQuery]]: ...
@overload
def metadata_index(
    records: Iterable[Buffer], groups: Literal[False], /
) -> list[str]: ...
@overload
def metadata_index(
    records: Iterable[Buffer], groups: Literal[True], /
) -> dict[str, list[tuple[str, str]]]: ...
@overload
def metadata_select[T](
    keys: Iterable[str],
    requests: list[MetadataQuery],
    prefixes: list[bytes],
    replies: Iterable[Iterable[Buffer]],
    factory: Callable[[MetadataFields], T],
    packed: Literal[False] = ...,
    missing: bool = ...,
    /,
) -> list[list[T]]: ...
@overload
def metadata_select[T](
    keys: Iterable[str],
    requests: list[MetadataQuery],
    prefixes: list[bytes],
    replies: Iterable[Iterable[Buffer]],
    factory: Callable[[MetadataFields], T],
    packed: Literal[True],
    missing: bool = ...,
    /,
) -> list[list[tuple[T, Buffer]]]: ...

class StorageError(Exception):
    code: int
    backend: str

class _Store:
    def execute(
        self,
        commands: Iterable[Iterable[object]],
        transaction: bool = ...,
        views: bool = ...,
    ) -> list[Any]: ...
    def close(self) -> None: ...
    def stats(self, reset: bool) -> dict[str, int]: ...

class RedisStore(_Store):
    def __init__(
        self,
        host: str | bytes = ...,
        port: int = ...,
        path: str | bytes | None = ...,
        username: str | bytes | None = ...,
        password: str | bytes | None = ...,
        db: int = ...,
        connect_timeout: float | None = ...,
        socket_timeout: float | None = ...,
        max_connections: int = ...,
        client_name: str | bytes | None = ...,
        keepalive: bool = ...,
        read_only: bool = ...,
        allowed_reads: Iterable[Iterable[object]] | None = ...,
    ) -> None: ...

class SQLiteStore(_Store):
    def __init__(
        self,
        path: str,
        timeout: float = ...,
        read_only: bool = ...,
        allowed_reads: Iterable[Iterable[object]] | None = ...,
    ) -> None: ...

def buffer(size: int, /) -> Buffer: ...
def apply(
    operation: str,
    mode: int,
    source: Buffer,
    destination: Buffer,
    window: int = ...,
    ignore_nans: bool = ...,
    ascending: bool = ...,
    argument: float = ...,
    /,
) -> int: ...
def build_stack(
    word: Word, stack: list[Column] | None, bindings: dict[str, object], /
) -> list[Column]: ...
def operate_word(
    word: Word, stack: list[Column], kind: str, bindings: dict[str, object], /
) -> None: ...
def word_quotations(word: Word, bindings: dict[str, object], /) -> list[Word]: ...
def alphabet_label(index: int, /) -> str: ...
def operate_column(
    column: Column, kind: str, bindings: dict[str, object], /
) -> None: ...
def generate(
    kind: str,
    range_: Range,
    values: Buffer,
    bindings: dict[str, object],
    value: float = ...,
    /,
) -> None: ...

class Graph:
    def __init__(self, stack: list[Column], bindings: dict[str, object], /) -> None: ...
    def bounds(self) -> tuple[datetime.date, datetime.date, Periodicity] | None: ...
    def evaluate(
        self, range_: Range, /
    ) -> tuple[NDArray[np.float64], dict[str, int | float]]: ...
