from __future__ import annotations

import datetime
import gc
import multiprocessing
import os
import socketserver
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Self
from unittest.mock import patch

import numpy as np
import pandas as pd
from redis.exceptions import DataError, ReadOnlyError, ResponseError

import pynto
from pynto import _native, database, message_bus
from pynto.connection import RedisConnection, SQLiteConnection, _prefix_command
from pynto.database import DataType, Metadata
from pynto.periods import Periodicity


def _bulk(value: bytes | None) -> bytes:
    if value is None:
        return b'$-1\r\n'
    return b'$' + str(len(value)).encode() + b'\r\n' + value + b'\r\n'


class _RedisFixture(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(('127.0.0.1', 0), _RedisHandler)
        self.commands: list[tuple[bytes, ...]] = []
        self.values: dict[bytes, bytes] = {}
        self.thread = threading.Thread(
            target=self.serve_forever, kwargs={'poll_interval': 0.01}
        )

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join()

    def store(self, **kwargs: object) -> _native.RedisStore:
        return _native.RedisStore(
            host='127.0.0.1',
            port=self.server_address[1],
            connect_timeout=1,
            **kwargs,
        )


class _RedisHandler(socketserver.StreamRequestHandler):
    server: _RedisFixture

    def handle(self) -> None:
        queued: list[tuple[bytes, ...]] | None = None
        invalid = False
        while True:
            try:
                line = self.rfile.readline()
            except (ConnectionAbortedError, ConnectionResetError):
                return
            if not line:
                return
            arguments = []
            for _ in range(int(line[1:])):
                size = int(self.rfile.readline()[1:])
                arguments.append(self.rfile.read(size))
                assert self.rfile.read(2) == b'\r\n'
            command = tuple(arguments)
            self.server.commands.append(command)
            name = command[0]
            if name == b'DROP':
                return
            if name == b'INCRDROP':
                self.server.values[b'counter'] = b'1'
                return
            if name == b'WAIT':
                time.sleep(0.15)
                reply = b'+PONG\r\n'
            elif name == b'MULTI':
                queued = []
                reply = b'+OK\r\n'
            elif name == b'EXEC':
                assert queued is not None
                reply = (
                    b'-EXECABORT invalid transaction\r\n'
                    if invalid
                    else b'*'
                    + str(len(queued)).encode()
                    + b'\r\n'
                    + b''.join(self.respond(item) for item in queued)
                )
                queued = None
                invalid = False
            elif name == b'BAD':
                invalid = queued is not None
                reply = b'-ERR unknown command\r\n'
            elif queued is not None:
                queued.append(command)
                reply = b'+QUEUED\r\n'
            else:
                reply = self.respond(command)
            try:
                self.wfile.write(reply)
                self.wfile.flush()
            except OSError:
                return

    def respond(self, command: tuple[bytes, ...]) -> bytes:
        name = command[0]
        if name in (b'AUTH', b'SELECT', b'CLIENT'):
            return b'+OK\r\n'
        if name == b'PING':
            return b'+PONG\r\n'
        if name == b'SET':
            self.server.values[command[1]] = command[2]
            return b'+OK\r\n'
        if name == b'GET':
            return _bulk(self.server.values.get(command[1]))
        if name in (b'HMGET', b'ZREM') and len(command) == 2:
            return b'-ERR wrong number of arguments\r\n'
        raise AssertionError(f'Unexpected fixture command: {name!r}')


class TestNativeRedisTransport(unittest.TestCase):
    def test_read_only_guards_cover_native_io_and_forwarded_compatibility_methods(
        self,
    ) -> None:
        with _RedisFixture() as server:
            server.values[b'allowed'] = b'value'
            store = server.store(
                read_only=True, allowed_reads=[('GET', b'allowed'), ('PING',)]
            )
            self.addCleanup(store.close)
            self.assertEqual(store.execute([('GET', b'allowed')]), [b'value'])
            with self.assertRaisesRegex(KeyError, 'Uncaptured'):
                store.execute([('GET', b'other')])
            with self.assertRaisesRegex(_native.StorageError, 'READONLY'):
                store.execute([('SET', b'allowed', b'changed')])
            connection = RedisConnection(
                host='127.0.0.1', port=server.server_address[1], read_only=True
            )
            self.addCleanup(connection.close)
            for operation in (
                lambda: connection.incr('counter'),
                lambda: connection.publish('channel', 'message'),
                lambda: connection.set('key', 'value'),
            ):
                with self.assertRaises(ReadOnlyError):
                    operation()
            self.assertEqual(server.commands, [(b'GET', b'allowed')])

    def test_setup_binary_transactions_and_independent_reply_owners(self) -> None:
        with _RedisFixture() as server:
            store = server.store(
                username='user',
                password=b'\0password\r\n',
                db=3,
                client_name='storage-test',
            )
            value = b'\0\xff\r\nbinary'
            key = b'\0\xffkey'
            try:
                self.assertEqual(
                    store.execute(
                        [('SET', key, value), ('GET', key)], transaction=True
                    ),
                    [b'OK', value],
                )
                replies = store.execute(
                    [('GET', key), ('GET', b'missing')], transaction=True, views=True
                )
                escaped = memoryview(replies[0])
                self.assertTrue(escaped.readonly)
                self.assertIsNone(replies[1])
                del replies
            finally:
                store.close()
            gc.collect()
            self.assertEqual(bytes(escaped), value)
            self.assertEqual(
                server.commands[:3],
                [
                    (b'AUTH', b'user', b'\0password\r\n'),
                    (b'SELECT', b'3'),
                    (b'CLIENT', b'SETNAME', b'storage-test'),
                ],
            )

    def test_server_errors_are_drained_before_reusing_a_connection(self) -> None:
        with _RedisFixture() as server:
            store = server.store()
            try:
                for transaction in (False, True):
                    with self.assertRaisesRegex(
                        _native.StorageError, 'unknown command'
                    ):
                        store.execute([('BAD',), ('PING',)], transaction=transaction)
                    self.assertEqual(store.execute([('PING',)]), [b'PONG'])
                self.assertEqual(store.stats(False)['connects'], 1)
            finally:
                store.close()

    def test_disconnect_and_timeout_discard_connections_without_replaying(self) -> None:
        with _RedisFixture() as server:
            store = server.store(socket_timeout=0.03)
            try:
                for command in ('INCRDROP', 'WAIT'):
                    with self.assertRaises(_native.StorageError):
                        store.execute([(command,)])
                    self.assertEqual(store.stats(False)['connections'], 0)
                    self.assertEqual(store.execute([('PING',)]), [b'PONG'])
                self.assertEqual(
                    sum(item[0] == b'INCRDROP' for item in server.commands), 1
                )
                self.assertEqual(server.values[b'counter'], b'1')
            finally:
                store.close()

    def test_invalid_options_and_closed_stores_fail_explicitly(self) -> None:
        for value in (float('nan'), float('inf'), -1):
            with self.assertRaises(ValueError):
                _native.RedisStore(socket_timeout=value)
        with _RedisFixture() as server:
            store = server.store()
            store.close()
            with self.assertRaisesRegex(_native.StorageError, 'closed'):
                store.execute([('PING',)])

    @unittest.skipUnless(hasattr(os, 'fork'), 'POSIX fork only')
    def test_idle_redis_pool_resets_after_fork_and_sqlite_rejects_inheritance(
        self,
    ) -> None:
        with _RedisFixture() as server:
            store = server.store()
            sqlite_store = _native.SQLiteStore(':memory:')
            self.addCleanup(store.close)
            self.addCleanup(sqlite_store.close)
            self.assertEqual(store.execute([('PING',)]), [b'PONG'])
            parent, child = multiprocessing.get_context('fork').Pipe(duplex=False)

            def forked(connection) -> None:
                try:
                    value = store.execute([('PING',)])
                    with self.assertRaisesRegex(_native.StorageError, 'after fork'):
                        sqlite_store.execute([('PING',)])
                    connection.send((value, store.stats(False)['connects']))
                finally:
                    connection.close()

            process = multiprocessing.get_context('fork').Process(
                target=forked, args=(child,)
            )
            process.start()
            child.close()
            try:
                self.assertTrue(parent.poll(10), 'Forked native I/O did not complete')
                self.assertEqual(parent.recv(), ([b'PONG'], 2))
                process.join(10)
                self.assertEqual(process.exitcode, 0)
                self.assertEqual(store.execute([('PING',)]), [b'PONG'])
                self.assertEqual(store.stats(False)['connects'], 1)
            finally:
                if process.is_alive():
                    process.terminate()
                    process.join(5)
                parent.close()


class TestNativeSQLiteStorage(unittest.TestCase):
    def setUp(self) -> None:
        self.store = _native.SQLiteStore(':memory:')

    def tearDown(self) -> None:
        self.store.close()

    def test_reentrant_buffer_exports_cannot_invalidate_command_sequences(self) -> None:
        commands: list[list[object]] = []
        first: list[object] = ['SETRANGE', b'first', 0]

        class Reentrant:
            def __buffer__(self, flags: int) -> memoryview:
                commands.clear()
                first.clear()
                return memoryview(b'value')

        first.append(Reentrant())
        commands.extend([first, ['GET', b'first']])
        self.assertEqual(self.store.execute(commands), [5, b'value'])

    def test_reentrant_close_prevents_commands_from_reopening_the_store(self) -> None:
        store = self.store

        class Closing:
            def __buffer__(self, flags: int) -> memoryview:
                store.close()
                return memoryview(b'value')

        with self.assertRaisesRegex(_native.StorageError, 'closed'):
            store.execute([('SETRANGE', b'key', 0, Closing())])

    def test_close_during_initialization_releases_partial_sqlite_handles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory, 'initializing.sqlite3'))
            with closing(sqlite3.connect(path)) as peer:
                peer.executescript(
                    'CREATE TABLE data(key BLOB PRIMARY KEY,value BLOB);'
                    'CREATE TABLE set_members(set_key TEXT,member BLOB,'
                    'PRIMARY KEY(set_key,member));'
                    'CREATE TABLE hash_values(hash_key TEXT,field TEXT,value BLOB,'
                    'PRIMARY KEY(hash_key,field));'
                )
                peer.execute('BEGIN EXCLUSIVE')
                store = _native.SQLiteStore.__new__(_native.SQLiteStore)
                started = threading.Event()

                class Reads:
                    def __iter__(self):
                        started.set()
                        return iter(())

                with ThreadPoolExecutor(max_workers=1) as executor:
                    initialized = executor.submit(
                        store.__init__, path, read_only=True, allowed_reads=Reads()
                    )
                    self.assertTrue(started.wait(5))
                    store.close()
                    peer.commit()
                    with self.assertRaisesRegex(
                        RuntimeError, 'closed during initialization'
                    ):
                        initialized.result(timeout=5)
                store.close()
            Path(path).unlink()

    def test_partial_blob_writes_preserve_gaps_suffixes_and_owned_reads(self) -> None:
        key = b'\0\xffkey'
        self.assertEqual(
            self.store.execute(
                [
                    ('SETRANGE', key, 3, b'abcd'),
                    ('SETRANGE', key, 4, b'XY'),
                    ('GETRANGE', key, 2, 5),
                    ('SETRANGE', key, 100, b''),
                ],
                transaction=True,
            ),
            [7, 7, b'\0aXY', 7],
        )
        values = self.store.execute([('GET', key), ('GET', b'missing')], views=True)
        escaped = memoryview(values[0])
        self.assertTrue(escaped.readonly)
        self.assertIsNone(values[1])
        del values
        self.store.close()
        gc.collect()
        self.assertEqual(bytes(escaped), b'\0\0\0aXYd')

    def test_hashes_lexical_bounds_and_binary_prefixes(self) -> None:
        self.assertEqual(
            self.store.execute(
                [
                    ('HSET', 'hash', 'first', b'\0\xff', 'second', 'old'),
                    ('HSET', 'hash', 'second', 'new'),
                    ('HMGET', 'hash', 'second', 'absent', 'first'),
                    ('HGETALL', 'hash'),
                    ('ZADD', 'set', 0, b'a\xff', 0, b'a\0', 0, b'b'),
                    ('ZRANGEBYLEX', 'set', b'[a', b'(b'),
                    ('ZREVRANGEBYLEX', 'set', '+', '-', 'LIMIT', 1, 1),
                    ('ZREM', 'set', b'a\0'),
                    ('HDEL', 'hash', 'first'),
                ]
            ),
            [
                2,
                0,
                [b'new', None, b'\0\xff'],
                [b'first', b'\0\xff', b'second', b'new'],
                3,
                [b'a\0', b'a\xff'],
                [b'a\xff'],
                1,
                1,
            ],
        )
        self.store.execute([('HSET', 'unicode:\u00ff', 'field', 'value')])
        self.assertEqual(
            self.store.execute(
                [('PYNTO.HASHKEYS', 'unicode:\u00ff'), ('PYNTO.LEXKEYS', 's')]
            ),
            [['unicode:\u00ff'.encode()], [b'set']],
        )

    def test_failed_write_batches_roll_back_hash_and_blob_changes(self) -> None:
        with self.assertRaisesRegex(_native.StorageError, 'too large'):
            self.store.execute(
                [
                    ('HSET', 'hash', 'field', 'value'),
                    ('SETRANGE', b'key', 1 << 50, b'value'),
                ],
                transaction=True,
            )
        self.assertEqual(
            self.store.execute([('HMGET', 'hash', 'field'), ('GET', b'key')]),
            [[None], None],
        )

    def test_concurrent_batches_are_independent_and_do_not_hold_the_gil(self) -> None:
        def operation(index: int) -> None:
            for step in range(10):
                key = f'{index}:{step}'.encode()
                self.assertEqual(
                    self.store.execute([('SET', key, key), ('GET', key)]),
                    [b'OK', key],
                )

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(operation, range(4)))

    def test_close_waits_for_inflight_sqlite_io_and_releases_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory, 'closing.sqlite3'))
            store = _native.SQLiteStore(path)
            entered = threading.Event()
            closing_store = threading.Event()

            class BlockingWrite:
                def __buffer__(self, flags: int) -> memoryview:
                    entered.set()
                    return memoryview(b'value')

            def close_store():
                closing_store.set()
                store.close()

            with closing(sqlite3.connect(path)) as peer:
                peer.execute('BEGIN IMMEDIATE')
                with ThreadPoolExecutor(max_workers=2) as executor:
                    writing = executor.submit(
                        store.execute, [('SET', b'key', BlockingWrite())]
                    )
                    self.assertTrue(entered.wait(5))
                    closed = executor.submit(close_store)
                    self.assertTrue(closing_store.wait(5))
                    peer.commit()
                    self.assertEqual(writing.result(timeout=5), [b'OK'])
                    closed.result(timeout=5)
            with self.assertRaisesRegex(_native.StorageError, 'closed'):
                store.execute([('GET', b'key')])
            Path(path).unlink()

    def test_current_sqlite_files_remain_bidirectionally_readable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory, 'current.sqlite3'))
            with closing(sqlite3.connect(path)) as old, old:
                old.execute(
                    'CREATE TABLE data(key BLOB PRIMARY KEY,value BLOB NOT NULL)'
                )
                old.execute('INSERT INTO data VALUES(?,?)', (b'\0key', b'original'))
            native = _native.SQLiteStore(path)
            try:
                self.assertEqual(native.execute([('GET', b'\0key')]), [b'original'])
                native.execute([('SETRANGE', b'\0key', 0, b'new')])
            finally:
                native.close()
            with closing(sqlite3.connect(path)) as old, old:
                self.assertEqual(
                    old.execute(
                        'SELECT value FROM data WHERE key=?', (b'\0key',)
                    ).fetchone(),
                    (b'newginal',),
                )

    def test_obsolete_schema_is_rejected_without_dropping_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory, 'obsolete.sqlite3'))
            with closing(sqlite3.connect(path)) as old, old:
                old.execute('CREATE TABLE data(key TEXT PRIMARY KEY,value BLOB)')
                old.execute('INSERT INTO data VALUES(?,?)', ('key', b'original'))
            with self.assertRaisesRegex(
                _native.StorageError, 'Unsupported SQLite schema'
            ):
                _native.SQLiteStore(path)
            with closing(sqlite3.connect(path)) as old, old:
                self.assertEqual(
                    old.execute('SELECT key,value FROM data').fetchall(),
                    [('key', b'original')],
                )

    def test_blob_tables_require_primary_keys_and_rowids_without_data_loss(
        self,
    ) -> None:
        for definition in (
            'CREATE TABLE data(key BLOB,value BLOB)',
            'CREATE TABLE data(key BLOB PRIMARY KEY,value BLOB) WITHOUT ROWID',
        ):
            with (
                self.subTest(definition=definition),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = str(Path(directory, 'unsupported.sqlite3'))
                with closing(sqlite3.connect(path)) as old, old:
                    old.execute(definition)
                    old.execute('INSERT INTO data VALUES(?,?)', (b'key', b'original'))
                with self.assertRaisesRegex(
                    _native.StorageError, 'Unsupported SQLite schema'
                ):
                    _native.SQLiteStore(path)
                with closing(sqlite3.connect(path)) as old:
                    self.assertEqual(
                        old.execute('SELECT key,value FROM data').fetchall(),
                        [(b'key', b'original')],
                    )

    def test_runtime_sqlite_errors_roll_back_the_entire_owned_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory, 'constraint.sqlite3'))
            with closing(sqlite3.connect(path)) as old, old:
                old.execute(
                    'CREATE TABLE data(key BLOB PRIMARY KEY,value BLOB NOT NULL)'
                )
                old.execute(
                    'CREATE TRIGGER reject_bad BEFORE INSERT ON data '
                    "WHEN NEW.key=x'626164' BEGIN SELECT RAISE(ABORT,'rejected'); END"
                )
            native = _native.SQLiteStore(path)
            try:
                with self.assertRaisesRegex(_native.StorageError, 'rejected'):
                    native.execute(
                        [('SET', b'good', b'value'), ('SET', b'bad', b'value')],
                        transaction=True,
                    )
                self.assertEqual(native.execute([('GET', b'good')]), [None])
                self.assertEqual(native.execute([('SET', b'next', b'ok')]), [b'OK'])
            finally:
                native.close()


class TestConnectionCompatibility(unittest.TestCase):
    def test_empty_redis_operations_keep_validation_errors(self) -> None:
        with _RedisFixture() as server:
            for decode in (False, True):
                with (
                    self.subTest(decode=decode),
                    closing(
                        RedisConnection(
                            host='127.0.0.1',
                            port=server.server_address[1],
                            decode_responses=decode,
                        )
                    ) as connection,
                ):
                    batch = connection.batch()
                    for operation in (
                        lambda: connection.hmset('hash', {}),
                        lambda: connection.zadd('set', {}),
                        lambda batch=batch: batch.hmset('hash', {}),
                        lambda batch=batch: batch.add_set_members('set', ()),
                    ):
                        with self.assertRaises(DataError):
                            operation()
                    for operation in (
                        lambda: connection.hmget('hash', ()),
                        lambda: connection.zrem('set'),
                    ):
                        with self.assertRaises(ResponseError):
                            operation()
                    batch.remove_set_members('set')
                    with self.assertRaises(ResponseError):
                        batch.execute()

    def test_empty_sqlite_operations_preserve_batch_result_positions(self) -> None:
        with closing(SQLiteConnection(':memory:')) as connection:
            connection.hmset('hash', {})
            connection.zadd('set', {})
            connection.zrem('set')
            self.assertEqual(connection.hmget('hash', ()), [])
            batch = connection.batch()
            batch.hmset('hash', {})
            batch.add_set_members('set', ())
            batch.remove_set_members('set')
            batch.hmget('hash', ())
            self.assertEqual(batch.execute(), [None, None, None, []])
            self.assertEqual(connection.hash_keys(), [])
            self.assertEqual(connection.lex_set_keys(), [])

    def test_native_redis_is_default_and_specialized_transport_is_observable(
        self,
    ) -> None:
        with _RedisFixture() as server:
            server.values[b'key'] = b'value'
            for decode, transport in ((False, 'native-hiredis'), (True, 'redis-py')):
                connection = RedisConnection(
                    host='127.0.0.1',
                    port=server.server_address[1],
                    socket_connect_timeout=1,
                    decode_responses=decode,
                )
                try:
                    self.assertEqual(connection.transport, transport)
                    self.assertEqual(
                        connection.get(b'key'), 'value' if decode else b'value'
                    )
                    self.assertEqual(connection.stats()['transport'], transport)
                finally:
                    connection.close()

    def test_connection_and_batch_keep_existing_sqlite_return_shapes(self) -> None:
        connection = SQLiteConnection(':memory:')
        try:
            batch = connection.batch()
            batch.set_range(b'key', 1, b'new')
            batch.hmset('hash', {'field': 123})
            batch.add_set_members('set', [b'first', b'second'])
            batch.get_range(b'key', 0, 3)
            batch.hmget('hash', ['field', 'missing'])
            batch.hgetall('hash')
            self.assertEqual(
                batch.execute(),
                [None, None, None, b'\0new', [b'123', None], {b'field': b'123'}],
            )
            self.assertEqual(batch.execute(), [])
            self.assertEqual(connection.get(b'missing'), b'')
            self.assertEqual(connection.stats()['transport'], 'native-sqlite')
        finally:
            connection.close()
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.get(b'key')

    def test_explicit_removed_backends_fail_and_message_bus_defaults_to_redis(
        self,
    ) -> None:
        for backend in ('s3', 'dynamodb', 'not-a-backend'):
            with (
                patch.object(database, '_CLIENT', None),
                patch.dict(os.environ, {'PYNTO_DATABASE': backend}),
                self.assertRaisesRegex(ValueError, 'redis or sqlite'),
            ):
                database.get_client()
        with (
            patch.object(message_bus, '_MESSAGE_BUS', None),
            patch.dict(os.environ, {'PYNTO_MESSAGE_BUS': 'sqs'}),
            self.assertRaisesRegex(ValueError, 'SQS support was removed'),
        ):
            message_bus.get_message_bus()
        with (
            patch.object(message_bus, '_MESSAGE_BUS', None),
            patch.dict(os.environ, {'PYNTO_MESSAGE_BUS': ''}),
        ):
            bus = message_bus.get_message_bus()
            self.assertIsInstance(bus, message_bus.RedisMessageBus)
            bus.connection.close()
        for name in ('use_s3', 'use_dynamodb', 'use_sqs_message_bus'):
            self.assertFalse(hasattr(pynto, name))

    def test_import_needs_neither_aws_nor_python_hiredis(self) -> None:
        script = """
import sys
class BlockOptionalImports:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('boto3', 'botocore', 'hiredis'):
            raise ImportError('Blocked optional dependency: ' + name)
sys.meta_path.insert(0, BlockOptionalImports())
import pynto
assert pynto.db.connection.transport == 'native-sqlite'
pynto.db.connection.close()
"""
        environment = dict(
            os.environ, PYNTO_DATABASE='sqlite', PYNTO_SQLITE_PATH=':memory:'
        )
        result = subprocess.run(
            [sys.executable, '-X', 'faulthandler', '-c', script],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class TestNativeMetadata(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = SQLiteConnection(':memory:')
        self.client = database.Db(connection=self.connection)
        self.addCleanup(self.connection.close)

    @staticmethod
    def metadata(
        key: str = 'frame', column: str = 'column', ordinal: int = 0
    ) -> Metadata:
        return Metadata(
            -123,
            456,
            Periodicity.B,
            DataType.F,
            key,
            ordinal,
            column,
            '',
            uuid.UUID('00112233-4455-6677-8899-aabbccddeeff'),
            datetime.datetime(2020, 1, 2, tzinfo=datetime.UTC),
            datetime.datetime(2021, 2, 3, tzinfo=datetime.UTC),
        )

    @staticmethod
    def reference(metadata: Metadata, legacy: bool = False) -> bytes:
        return struct.pack(
            database.OLD_METADATA_FORMAT if legacy else database.METADATA_FORMAT,
            metadata.key.encode(),
            metadata.col_header.encode(),
            metadata.row_header.encode(),
            metadata.ordinal,
            metadata.start,
            metadata.stop,
            metadata.periodicity.code.encode(),
            metadata.type_.name.encode(),
            metadata.create_timestamp.timestamp(),
            metadata.update_timestamp.timestamp(),
            metadata.id_.bytes,
        )

    def save_metadata(self, *values: bytes) -> None:
        batch = self.connection.batch()
        batch.add_set_members(database.INDEX, values)
        batch.execute()

    def test_current_codec_matches_original_struct_bytes_and_legacy_reader(
        self,
    ) -> None:
        metadata = self.metadata()
        expected = self.reference(metadata)
        self.assertEqual(metadata.pack(keep_timestamp=True), expected)
        for packed in (expected, self.reference(metadata, legacy=True)):
            actual = Metadata.unpack(packed)
            self.assertEqual(actual.id_, metadata.id_)
            self.assertEqual(actual.start, -123)
            self.assertEqual(actual.stop, 456)
            self.assertEqual(
                actual.update_timestamp.timestamp(),
                metadata.update_timestamp.timestamp(),
            )
            self.assertIsNone(actual.update_timestamp.tzinfo)
            self.assertEqual(actual.pack(keep_timestamp=True), expected)
        unchanged = metadata.update_timestamp
        fresh = Metadata.unpack(metadata.pack())
        self.assertEqual(metadata.update_timestamp, unchanged)
        self.assertGreater(fresh.update_timestamp.timestamp(), unchanged.timestamp())
        metadata.key = '\u00e9' * 48
        self.assertEqual(metadata.pack(keep_timestamp=True), self.reference(metadata))
        metadata.key += '\u00e9'
        with self.assertRaisesRegex(ValueError, '98 bytes > 96'):
            metadata.pack()

    def test_bulk_order_duplicates_prefix_coverage_and_mutable_facades(self) -> None:
        records = [
            self.metadata('alpha', 'z', 1),
            self.metadata('alpha', 'a', 0),
            self.metadata('alpha', 'legacy', 0),
            self.metadata('beta', 'b', 0),
        ]
        self.save_metadata(
            *(self.reference(value, legacy=i == 2) for i, value in enumerate(records))
        )
        self.connection.stats(reset=True)
        actual = self.client.get_metadata_many(['alpha#a', 'beta', 'alpha#a', 'alpha'])
        self.assertEqual(
            [[value.col_header for value in group] for group in actual],
            [['a'], ['b'], ['a'], ['legacy', 'a', 'z']],
        )
        actual[0][0].start = 999
        self.assertEqual(actual[2][0].start, -123)
        self.assertEqual(self.connection.stats()['commands'], 2)
        self.assertEqual(self.connection.stats()['batches'], 1)

    def test_selected_columns_use_layout_specific_queries_without_frame_overfetch(
        self,
    ) -> None:
        self.save_metadata(
            *(
                self.reference(self.metadata('wide', f'column-{i:03}', i))
                for i in range(100)
            )
        )
        self.connection.stats(reset=True)
        result = self.client.get_metadata_many(['wide#column-052'] * 3)
        self.assertEqual([group[0].ordinal for group in result], [52] * 3)
        self.assertEqual(self.connection.stats()['commands'], 2)
        self.assertEqual(
            self.connection.stats()['received_bytes'], database.METADATA_SIZE
        )
        legacy = self.metadata('wide', 'legacy', 101)
        self.save_metadata(self.reference(legacy, legacy=True))
        self.assertEqual(self.client.get_metadata('wide#legacy')[0].ordinal, 101)

    def test_wildcards_rows_missing_key_order_and_scalar_overrides(self) -> None:
        records = [
            self.metadata('frame', col, i)
            for i, col in enumerate(('abc', 'abd', 'xyz'))
        ]
        for i, value in enumerate(records):
            value.row_header = f'row-{i}'
        self.save_metadata(*(self.reference(value) for value in records))
        actual = self.client.get_metadata_many(['frame#ab*', 'frame#abc$row-*'])
        self.assertEqual(
            [[value.col_header for value in group] for group in actual],
            [['abc', 'abd'], ['abc']],
        )
        with self.assertRaisesRegex(KeyError, 'first-missing'):
            self.client.get_metadata_many(['first-missing', 'second-missing'])
        with patch.object(
            self.client, 'get_metadata', return_value=records
        ) as overridden:
            self.assertEqual(
                self.client.get_metadata_many(['custom', 'custom']), [records, records]
            )
            self.assertEqual(overridden.call_count, 2)

    def test_replaced_connection_methods_are_not_bypassed(self) -> None:
        record = self.reference(self.metadata())
        with patch.object(
            self.connection, 'set_members_by_prefix', return_value=[record]
        ) as hook:
            actual = self.client.get_metadata_many(['frame', 'frame'])
            self.assertEqual(hook.call_count, 1)
            self.assertIsNot(actual[0][0], actual[1][0])

    def test_invalid_native_codec_and_query_inputs_raise_instead_of_crashing(
        self,
    ) -> None:
        for size in (0, 269, 271, 557, 559):
            with self.assertRaises(ValueError):
                _native.metadata_unpack(b'\0' * size)
        with self.assertRaises(TypeError):
            _native.metadata_select(
                ['frame'], [(b'frame', None)], [1], [[]], lambda _: None
            )
        with self.assertRaises(ValueError):
            _native.metadata_select(
                ['frame'], [(b'frame', None)], [b'z'], [[]], lambda _: None
            )

    def test_factory_reentrancy_does_not_invalidate_metadata_plans(self) -> None:
        keys = ['first', 'second']
        prefixes, requests = _native.metadata_queries(keys)
        replies = [
            [self.reference(self.metadata('first'))],
            [self.reference(self.metadata('second'))],
        ]

        def factory(fields: _native.MetadataFields) -> Metadata:
            keys.clear()
            prefixes.clear()
            requests.clear()
            replies.clear()
            return Metadata._from_native(fields)

        result = _native.metadata_select(keys, requests, prefixes, replies, factory)
        self.assertEqual([group[0].key for group in result], ['first', 'second'])

    def test_enumeration_handles_current_and_long_legacy_keys_in_ordinal_order(
        self,
    ) -> None:
        legacy = self.metadata('legacy-' + 'x' * 100, 'before', 0)
        current = self.metadata('current', 'later', 1)
        self.save_metadata(self.reference(legacy, legacy=True), self.reference(current))
        self.assertEqual(self.client.keys(), ['current', legacy.key])
        self.assertEqual(
            self.client.all_series(),
            {legacy.key: [('before', '')], 'current': [('later', '')]},
        )


class TestRawDatabaseTransfers(unittest.TestCase):
    def setUp(self) -> None:
        self.source = database.Db(connection=SQLiteConnection(':memory:'))
        self.destination = database.Db(connection=SQLiteConnection(':memory:'))
        self.addCleanup(self.source.connection.close)
        self.addCleanup(self.destination.connection.close)

    @staticmethod
    def save(
        client: database.Db, metadata: Metadata, data: bytes, legacy: bool = False
    ) -> bytes:
        packed = TestNativeMetadata.reference(metadata, legacy)
        client.connection._execute(
            [('SET', metadata.data_key, data), ('ZADD', database.INDEX, 0, packed)],
            transaction=True,
        )
        return packed

    def test_copy_and_new_frame_sync_preserve_raw_mixed_and_legacy_records(
        self,
    ) -> None:
        records = []
        for ordinal, (type_, data) in enumerate(
            (
                (DataType.F, struct.pack('<QQ', 0x7FF8000000001234, 1 << 63)),
                (DataType.N, struct.pack('<qq', 2**53 + 1, -(2**53) - 1)),
                (DataType.B, b'\x00\x01'),
            )
        ):
            metadata = TestNativeMetadata.metadata('mixed', type_.name, ordinal)
            metadata.id_ = uuid.uuid4()
            metadata.type_ = type_
            metadata.start, metadata.stop = ordinal, ordinal + 2
            metadata.row_header = 'row$literal'
            records.append((metadata, data, self.save(self.source, metadata, data)))
        legacy = TestNativeMetadata.metadata('legacy-' + 'x' * 100, 'y' * 100)
        legacy.id_ = uuid.uuid4()
        legacy.start, legacy.stop = 0, 1
        records.append(
            (legacy, b'\0' * 8, self.save(self.source, legacy, b'\0' * 8, True))
        )
        for operation in (database.copy_data, database.sync_data):
            with (
                self.subTest(operation=operation.__name__),
                patch.object(database.Db, '__getitem__', side_effect=AssertionError),
                patch.object(database.Db, '__setitem__', side_effect=AssertionError),
                patch.object(Metadata, 'pack', side_effect=AssertionError),
            ):
                self.destination.connection.clear()
                self.source.connection.stats(reset=True)
                result = operation(self.source, self.destination)
            self.assertCountEqual(
                self.destination.connection.set_members(database.INDEX),
                [packed for _, _, packed in records],
            )
            for metadata, data, _ in records:
                self.assertEqual(
                    self.destination.connection.get(metadata.data_key), data
                )
            self.assertEqual(self.source.connection.stats()['result_copy_bytes'], 0)
            if result is not None:
                self.assertEqual(result.frames_copied, 2)
                self.assertEqual(result.series_copied, 4)

    def test_copy_replaces_matching_columns_without_tails_or_orphan_keys(
        self,
    ) -> None:
        metadata = TestNativeMetadata.metadata('frame')
        metadata.start, metadata.stop = 0, 1
        packed = self.save(self.source, metadata, b'source!!')
        old = TestNativeMetadata.metadata('frame')
        old.id_ = uuid.uuid4()
        old.start, old.stop = 0, 3
        self.save(self.destination, old, b'old-data' * 3)
        kept = TestNativeMetadata.metadata('frame', 'destination-only', 1)
        kept.id_ = uuid.uuid4()
        kept.start, kept.stop = 0, 1
        kept_packed = self.save(self.destination, kept, b'keptdata')
        for _ in range(2):
            database.copy_data(self.source, self.destination)
            self.assertEqual(
                self.destination.connection.get(metadata.data_key), b'source!!'
            )
            self.assertEqual(self.destination.connection.get(old.data_key), b'')
            self.assertEqual(
                self.destination.connection.get(kept.data_key), b'keptdata'
            )
            self.assertCountEqual(
                self.destination.connection.set_members(database.INDEX),
                [packed, kept_packed],
            )
        self.destination.connection._execute(
            [('SET', metadata.data_key, b'longer-existing-value')]
        )
        database.copy_data(self.source, self.destination)
        self.assertEqual(
            self.destination.connection.get(metadata.data_key), b'source!!'
        )

    def test_copy_cleanup_cannot_delete_columns_written_in_another_frame_or_batch(
        self,
    ) -> None:
        count = database.COPY_BATCH_SIZE + 2
        ids = [uuid.uuid4() for _ in range(count)]
        records = []
        for ordinal in range(count):
            frame = 'a-wide' if ordinal < count - 1 else 'z-narrow'
            header = f'column{ordinal:03}'
            metadata = TestNativeMetadata.metadata(frame, header, ordinal)
            metadata.id_ = ids[ordinal]
            metadata.start, metadata.stop = 0, 1
            data = struct.pack('<q', ordinal)
            packed = self.save(self.source, metadata, data)
            records.append((metadata, data, packed))
            old = TestNativeMetadata.metadata(frame, header, ordinal)
            old.id_ = ids[(ordinal + 1) % count]
            old.start, old.stop = 0, 1
            self.save(self.destination, old, b'old-data')
        with (
            patch.object(database.Db, '__getitem__', side_effect=AssertionError),
            patch.object(database.Db, '__setitem__', side_effect=AssertionError),
        ):
            database.copy_data(self.source, self.destination)
        self.assertCountEqual(
            self.destination.connection.set_members(database.INDEX),
            [packed for _, _, packed in records],
        )
        for metadata, data, _ in records:
            self.assertEqual(self.destination.connection.get(metadata.data_key), data)

    def test_auxiliary_keys_fields_and_members_remain_binary_and_prefix_scoped(
        self,
    ) -> None:
        key = b'aux[*]:\xff\0hash'
        set_key = b'aux[*]:\xff\0set'
        self.source.connection._execute(
            [
                ('HSET', key, b'\xff\0field', b'\0\xffvalue', b'', b''),
                ('ZADD', set_key, 0, b'\xff\0member', 0, b''),
                ('HSET', b'unselected', b'field', b'value'),
            ]
        )
        self.destination.connection._execute([('HSET', key, b'kept', b'kept-value')])
        database.copy_data(self.source, self.destination, auxiliary_prefix='aux[*]:')
        self.assertEqual(
            self.destination.connection.hgetall(key),
            {b'\xff\0field': b'\0\xffvalue', b'': b'', b'kept': b'kept-value'},
        )
        self.assertEqual(
            self.destination.connection.set_members(set_key), [b'', b'\xff\0member']
        )
        self.assertEqual(self.destination.connection.hgetall(b'unselected'), {})

    def test_corrupt_columns_are_rejected_before_destination_batch_changes(
        self,
    ) -> None:
        good = TestNativeMetadata.metadata('frame', 'good')
        good.start, good.stop = 0, 1
        bad = TestNativeMetadata.metadata('frame', 'bad', 1)
        bad.id_ = uuid.uuid4()
        bad.start, bad.stop = 0, 1
        self.save(self.source, good, b'gooddata')
        old = TestNativeMetadata.metadata('frame', 'good')
        old.id_ = uuid.uuid4()
        old.start, old.stop = 0, 1
        old_packed = self.save(self.destination, old, b'original')
        for data in (b'short', b'too-long-data'):
            with self.subTest(length=len(data)):
                self.save(self.source, bad, data)
                with self.assertRaisesRegex(ValueError, 'Truncated|corrupt'):
                    database.copy_data(self.source, self.destination)
                self.assertEqual(
                    self.destination.connection.get(old.data_key), b'original'
                )
                self.assertEqual(self.destination.connection.get(good.data_key), b'')
                self.assertEqual(
                    self.destination.connection.set_members(database.INDEX),
                    [old_packed],
                )

    def test_sync_append_preserves_legacy_layout_and_destination_identity(
        self,
    ) -> None:
        source = TestNativeMetadata.metadata('legacy-' + 'x' * 100, 'y' * 100)
        source.start, source.stop = 0, 7
        source.type_ = DataType.N
        destination = TestNativeMetadata.metadata(source.key, source.col_header)
        destination.id_ = uuid.uuid4()
        destination.start, destination.stop = 2, 5
        destination.type_ = DataType.N
        source_data = struct.pack('<7q', *(2**53 + i for i in range(7)))
        initial = struct.pack('<3q', 11, 12, 13)
        self.save(self.source, source, source_data, True)
        before = self.save(self.destination, destination, initial, True)
        with (
            patch.object(database.Db, '__getitem__', side_effect=AssertionError),
            patch.object(database.Db, '__setitem__', side_effect=AssertionError),
            patch.object(Metadata, 'pack', side_effect=AssertionError),
        ):
            result = database.sync_data(self.source, self.destination)
        self.assertEqual(result.series_appended, 1)
        self.assertEqual(result.series_skipped_older, 1)
        self.assertEqual(
            self.destination.connection.get(destination.data_key),
            initial + source_data[5 * 8 :],
        )
        self.assertEqual(self.destination.connection.get(source.data_key), b'')
        after = self.destination.connection.set_members(database.INDEX)[0]
        self.assertEqual(len(after), database.OLD_METADATA_SIZE)
        self.assertEqual(after[:520], before[:520])
        self.assertEqual(after[524:534], before[524:534])
        self.assertEqual(after[542:], before[542:])
        self.assertEqual(struct.unpack_from('<l', after, 520)[0], 7)
        self.assertGreater(
            struct.unpack_from('<d', after, 534)[0],
            struct.unpack_from('<d', before, 534)[0],
        )
        result = database.sync_data(self.source, self.destination)
        self.assertEqual(result.series_current, 1)
        self.assertEqual(result.series_appended, 0)

    def test_zero_length_columns_preserve_empty_and_absent_data_keys(self) -> None:
        empty = TestNativeMetadata.metadata('frame', 'empty')
        empty.start = empty.stop = 0
        empty_packed = self.save(self.source, empty, b'')
        absent = TestNativeMetadata.metadata('frame', 'absent', 1)
        absent.id_ = uuid.uuid4()
        absent.start = absent.stop = 0
        absent_packed = TestNativeMetadata.reference(absent)
        self.source.connection._execute([('ZADD', database.INDEX, 0, absent_packed)])
        self.destination.connection._execute(
            [
                ('SET', absent.data_key, b'old-data'),
                ('SET', empty.data_key, b'old-data'),
            ]
        )
        with (
            patch.object(database.Db, '__getitem__', side_effect=AssertionError),
            patch.object(database.Db, '__setitem__', side_effect=AssertionError),
        ):
            database.copy_data(self.source, self.destination)
        self.assertEqual(
            self.destination.connection._execute(
                [('GET', empty.data_key), ('GET', absent.data_key)]
            ),
            [b'', None],
        )
        self.assertCountEqual(
            self.destination.connection.set_members(database.INDEX),
            [empty_packed, absent_packed],
        )

    def test_overridden_connection_methods_keep_the_raw_compatibility_path(
        self,
    ) -> None:
        metadata = TestNativeMetadata.metadata('frame')
        metadata.start, metadata.stop = 0, 1
        packed = self.save(self.source, metadata, b'\xff\0data!!')
        self.source.connection.hmset('aux:hash', {b'\xfffield': b'\0value'})
        with (
            patch.object(
                self.source.connection, 'get', wraps=self.source.connection.get
            ) as read,
            patch.object(
                self.destination.connection,
                'batch',
                wraps=self.destination.connection.batch,
            ) as batch,
            patch.object(
                self.destination.connection,
                'hmset',
                wraps=self.destination.connection.hmset,
            ) as hash_write,
            patch.object(_native, 'transfer_columns', side_effect=AssertionError),
            patch.object(_native, 'transfer_keys', side_effect=AssertionError),
            patch.object(database.Db, '__getitem__', side_effect=AssertionError),
            patch.object(database.Db, '__setitem__', side_effect=AssertionError),
        ):
            database.copy_data(self.source, self.destination, auxiliary_prefix='aux:')
        read.assert_called_once_with(metadata.data_key)
        self.assertEqual(batch.call_count, 1)
        hash_write.assert_called_once_with(b'aux:hash', {b'\xfffield': b'\0value'})
        self.assertEqual(
            self.destination.connection.get(metadata.data_key), b'\xff\0data!!'
        )
        self.assertEqual(
            self.destination.connection.set_members(database.INDEX), [packed]
        )

    def test_metadata_buffer_exports_cannot_change_pending_transfer_cleanup(
        self,
    ) -> None:
        metadata = TestNativeMetadata.metadata('frame')
        metadata.start, metadata.stop = 0, 1
        packed = self.save(self.source, metadata, b'new-data')
        old = TestNativeMetadata.metadata('frame')
        old.id_ = uuid.uuid4()
        old.start, old.stop = 0, 1
        old_packed = self.save(self.destination, old, b'old-data')
        removed = [(old.data_key, old_packed)]
        plans, plan = [], []
        exports = 0

        class Reentrant:
            def __buffer__(self, flags: int) -> memoryview:
                nonlocal exports
                exports += 1
                plans.clear()
                plan.clear()
                removed.clear()
                return memoryview(packed if exports == 1 else b'not-metadata')

        plan.extend([metadata, 0, 1, metadata.data_key, 0, removed, Reentrant(), True])
        plans.append(plan)
        _native.transfer_columns(
            self.source.connection._store, self.destination.connection._store, plans
        )
        self.assertEqual(
            self.destination.connection.set_members(database.INDEX), [packed]
        )
        self.assertEqual(self.destination.connection.get(old.data_key), b'')
        self.assertEqual(
            self.destination.connection.get(metadata.data_key), b'new-data'
        )
        self.assertEqual(exports, 1)

    def test_clearing_an_alias_of_the_source_is_rejected_before_deleting(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, 'shared.sqlite3')
            with (
                closing(SQLiteConnection(path)) as first,
                closing(SQLiteConnection(path)) as second,
            ):
                source, destination = (
                    database.Db(connection=first),
                    database.Db(connection=second),
                )
                metadata = TestNativeMetadata.metadata('frame')
                metadata.start, metadata.stop = 0, 1
                packed = self.save(source, metadata, b'original')
                for operation in (database.copy_data, database.sync_data):
                    with self.subTest(operation=operation.__name__):
                        with self.assertRaisesRegex(ValueError, 'source connection'):
                            operation(source, destination, clear=True)
                        self.assertEqual(first.get(metadata.data_key), b'original')
                        self.assertEqual(first.set_members(database.INDEX), [packed])

    @unittest.skipUnless(
        os.environ.get('PYNTO_TEST_REDIS') == '1',
        'disposable Redis keys enabled explicitly',
    )
    def test_public_redis_sqlite_helpers_round_trip_only_disposable_raw_keys(
        self,
    ) -> None:
        namespace = f'pynto-transfer[{uuid.uuid4().hex}]:'
        key = namespace + 'frame'
        hash_key = namespace.encode() + b'\xff\0hash'
        set_key = namespace.encode() + b'\xff\0set'
        options = database._redis_kwargs_from_env() | {
            'socket_connect_timeout': 5,
            'socket_timeout': 15,
        }
        with closing(RedisConnection(**options)) as connection:
            redis = database.Db(connection=connection)
            metadata = TestNativeMetadata.metadata(key)
            metadata.id_ = uuid.uuid4()
            metadata.type_ = DataType.N
            metadata.start, metadata.stop = 0, 2
            data = struct.pack('<2q', 2**53 + 1, -(2**53) - 1)
            try:
                packed = self.save(redis, metadata, data)
                connection._execute(
                    [
                        ('HSET', hash_key, b'\xfffield', b'\0value'),
                        ('ZADD', set_key, 0, b'\xffmember'),
                    ]
                )
                original_keys = database.Db.keys

                def scoped_keys(client, prefix=None):
                    return [
                        frame
                        for frame in original_keys(client, prefix)
                        if frame.startswith(namespace)
                    ]

                with (
                    tempfile.TemporaryDirectory() as directory,
                    patch.dict(
                        os.environ,
                        {'PYNTO_SQLITE_PATH': str(Path(directory, 'copy.sqlite3'))},
                    ),
                    patch.object(database.Db, 'keys', scoped_keys),
                    patch.object(
                        database, '_redis_kwargs_from_env', return_value=options
                    ),
                    patch.object(
                        database.Db, '__getitem__', side_effect=AssertionError
                    ),
                    patch.object(
                        database.Db, '__setitem__', side_effect=AssertionError
                    ),
                ):
                    database.copy_redis_to_sqlite(auxiliary_prefix=namespace)
                    with closing(SQLiteConnection()) as sqlite:
                        self.assertEqual(sqlite.get(metadata.data_key), data)
                        self.assertEqual(sqlite.set_members(database.INDEX), [packed])
                        self.assertEqual(
                            sqlite.hgetall(hash_key), {b'\xfffield': b'\0value'}
                        )
                        self.assertEqual(sqlite.set_members(set_key), [b'\xffmember'])
                        replacement = struct.pack('<2q', 99, 100)
                        sqlite._execute(
                            [
                                ('SET', metadata.data_key, replacement),
                                ('HSET', hash_key, b'\xfffield', b'\0changed'),
                            ]
                        )
                    database.copy_sqlite_to_redis(auxiliary_prefix=namespace)
                    self.assertEqual(connection.get(metadata.data_key), replacement)
                    self.assertEqual(
                        connection.hgetall(hash_key), {b'\xfffield': b'\0changed'}
                    )
                    self.assertEqual(database.sync_redis_to_sqlite().series_current, 1)
                    with closing(SQLiteConnection()) as sqlite:
                        metadata.stop = 3
                        sqlite._execute(
                            [
                                (
                                    'SETRANGE',
                                    metadata.data_key,
                                    16,
                                    struct.pack('<q', 101),
                                ),
                                ('ZREM', database.INDEX, packed),
                                (
                                    'ZADD',
                                    database.INDEX,
                                    0,
                                    TestNativeMetadata.reference(metadata),
                                ),
                            ],
                            transaction=True,
                        )
                    self.assertEqual(database.sync_sqlite_to_redis().series_appended, 1)
                    self.assertEqual(
                        connection.get(metadata.data_key),
                        struct.pack('<3q', 99, 100, 101),
                    )
            finally:
                batch = connection.batch()
                for saved, record in redis._metadata_records(key):
                    batch.delete(saved.data_key)
                    batch.remove_set_members(database.INDEX, bytes(record))
                batch.delete(metadata.data_key)
                batch.delete(hash_key)
                batch.delete(set_key)
                batch.execute()
                self.assertEqual(redis._metadata_records(key), [])
                self.assertEqual(connection.hgetall(hash_key), {})
                self.assertEqual(connection.set_members(set_key), [])


class TestNativeDatabaseReads(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = SQLiteConnection(':memory:')
        self.client = database.Db(connection=self.connection)
        self.addCleanup(self.connection.close)

    def test_single_column_reply_becomes_an_independent_writable_result(self) -> None:
        frame = pd.DataFrame(
            {'value': [1, 2**53 + 1, -(2**53) - 1]},
            index=Periodicity.B[:3].to_index(),
            dtype=np.int64,
        )
        self.client['frame'] = frame
        metadata = self.client.get_metadata('frame')
        owner, flags = _native.read_columns(self.connection._store, metadata, 0, 3)
        self.assertEqual(flags, 0)
        self.assertFalse(memoryview(owner).readonly)
        result = np.ndarray((3, 1), dtype=np.int64, buffer=owner, order='F')
        np.testing.assert_array_equal(result[:, 0], frame['value'])
        result[0, 0] = 77
        pd.testing.assert_frame_equal(self.client['frame'], frame)
        self.connection.close()
        gc.collect()
        self.assertEqual(result[0, 0], 77)
        self.assertEqual(result[1, 0], 2**53 + 1)

    def test_nonoverlapping_boolean_columns_do_not_read_the_last_byte(self) -> None:
        frame = pd.DataFrame({'value': [True]}, index=Periodicity.B[:1].to_index())
        self.client['frame'] = frame
        actual = self.client['frame', 3:5]
        self.assertEqual(actual.dtypes.iloc[0], np.dtype(bool))
        np.testing.assert_array_equal(actual.to_numpy(), [[False], [False]])

    def test_corrupt_direct_reads_raise_and_connection_hooks_remain_accessible(
        self,
    ) -> None:
        frame = pd.DataFrame({'value': [1.0, 2.0]}, index=Periodicity.B[:2].to_index())
        self.client['frame'] = frame
        metadata = self.client.get_metadata('frame')[0]
        batch = self.connection.batch()
        batch.delete(metadata.data_key)
        batch.set_range(metadata.data_key, 0, b'\0')
        batch.execute()
        with self.assertRaisesRegex(ValueError, 'Truncated or corrupt'):
            self.client['frame']
        with patch.object(self.connection, 'batch') as hook:
            hook.return_value.execute.return_value = [frame.to_numpy().tobytes()]
            pd.testing.assert_frame_equal(self.client['frame'], frame)
            hook.assert_called_once()

    def test_read_only_replay_guards_cannot_be_bypassed_by_native_graph_or_crud(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, 'replay.sqlite3')
            writer = SQLiteConnection(path)
            frame = pd.DataFrame(
                {'value': [1.0, 2.0]}, index=Periodicity.B[:2].to_index()
            )
            client = database.Db(connection=writer)
            client['frame'] = frame
            metadata = client.get_metadata('frame')
            writer.close()
            prefixes, _ = _native.metadata_queries(['frame'])
            allowed = [
                *(_prefix_command(database.INDEX, prefix) for prefix in prefixes),
                ('GETRANGE', metadata[0].data_key, 0, 15),
            ]
            reader = SQLiteConnection(path, read_only=True, allowed_reads=allowed)
            try:
                client = database.Db(connection=reader)
                with patch.object(database, '_CLIENT', client):
                    evaluator = pynto.load('frame').values
                    np.testing.assert_array_equal(evaluator[:], [[1.0], [2.0]])
                    self.assertEqual(evaluator.stats['native_storage_requests'], 1)
                with self.assertRaisesRegex(KeyError, 'Uncaptured'):
                    client['frame', 0:1]
                with self.assertRaisesRegex(sqlite3.OperationalError, 'READONLY'):
                    client['frame', True] = frame
                with self.assertRaisesRegex(sqlite3.OperationalError, 'READONLY'):
                    del client['frame']
                with self.assertRaisesRegex(sqlite3.OperationalError, 'READONLY'):
                    reader.clear()
                pd.testing.assert_frame_equal(client['frame'], frame)
            finally:
                reader.close()


class TestNativeDatabaseWrites(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = SQLiteConnection(':memory:')
        self.client = database.Db(connection=self.connection)
        self.addCleanup(self.connection.close)

    @staticmethod
    def series(values: object, start: int, dtype: object = np.float64) -> pd.Series:
        array = np.asarray(values, dtype=dtype)
        return pd.Series(
            array,
            index=Periodicity.B[start : start + len(array)].to_index(),
            name='value',
            copy=False,
        )

    def test_partial_prepend_retains_exact_tail_and_update_identity(self) -> None:
        for dtype, values in (
            (np.float64, [10, 11, 12, 13, 14]),
            (np.int64, [2**53 + i for i in range(5)]),
            (np.bool_, [True, False, True, False, True]),
        ):
            key = np.dtype(dtype).name
            with self.subTest(dtype=key):
                original = self.series(values, 10, dtype)
                self.client[key] = original
                before = self.client.get_metadata(key)[0]
                incoming = self.series(np.arange(5) % 2, 7, dtype)
                self.client[key] = incoming
                expected = pd.concat([incoming, original.iloc[2:]]).asfreq('B')
                pd.testing.assert_frame_equal(self.client[key], expected.to_frame())
                after = self.client.get_metadata(key)[0]
                self.assertEqual(after.id_, before.id_)
                self.assertEqual(after.create_timestamp, before.create_timestamp)
                self.assertEqual((after.start, after.stop), (7, 15))

    def test_contiguous_strided_and_byteswapped_writes_have_correct_ownership(
        self,
    ) -> None:
        for label, array, copied in (
            ('contiguous', np.arange(6, dtype=np.int64), False),
            ('strided', np.arange(12, dtype=np.int64)[::2], True),
            ('reversed', np.arange(6, dtype=np.float64)[::-1], True),
            ('byteswapped', np.arange(6, dtype='>i8'), True),
        ):
            with self.subTest(label=label):
                incoming = self.series(array, 0, array.dtype)
                self.connection.stats(reset=True)
                self.client[label] = incoming
                self.assertEqual(
                    self.connection.stats()['write_copy_bytes'],
                    array.nbytes if copied else 0,
                )
                expected = np.array(
                    array, dtype=array.dtype.newbyteorder('='), copy=True
                )
                np.testing.assert_array_equal(
                    self.client[label].to_numpy()[:, 0], expected
                )
                array[:] = 99
                np.testing.assert_array_equal(
                    self.client[label].to_numpy()[:, 0],
                    expected,
                )

    def test_failed_overwrite_preserves_existing_data_and_metadata(self) -> None:
        original = self.series([1, 2, 3], 0).to_frame()
        self.client['frame'] = original
        before = self.client._metadata_records('frame')
        invalid = original.rename(columns={'value': 'x' * 65})
        with self.assertRaisesRegex(ValueError, '65 bytes > 64'):
            self.client['frame', True] = invalid
        pd.testing.assert_frame_equal(self.client['frame'], original)
        self.assertEqual(
            bytes(self.client._metadata_records('frame')[0][1]), bytes(before[0][1])
        )
        replacement = self.series([7, 8], 4).to_frame()
        self.client['frame', True] = replacement
        self.assertEqual(self.connection.get(before[0][0].data_key), b'')
        pd.testing.assert_frame_equal(self.client['frame'], replacement)

    def test_new_float_trimming_all_nan_and_updates_match_existing_contract(
        self,
    ) -> None:
        incoming = self.series([np.nan, 2, 3, np.nan], 0)
        self.client['trimmed'] = incoming
        self.assertEqual(
            (
                self.client.get_metadata('trimmed')[0].start,
                self.client.get_metadata('trimmed')[0].stop,
            ),
            (1, 3),
        )
        self.client['trimmed'] = self.series([np.nan] * 4, 0)
        self.assertEqual(len(self.client['trimmed']), 4)
        self.assertTrue(self.client['trimmed'].isna().all().all())
        self.client['all-nan'] = self.series([np.nan] * 4, 0)
        self.assertEqual(len(self.client['all-nan']), 4)

    def test_legacy_record_updates_and_deletes_use_exact_original_members(self) -> None:
        metadata = TestNativeMetadata.metadata('legacy', 'value', 4)
        metadata.start, metadata.stop = 10, 15
        metadata.type_ = DataType.N
        packed = TestNativeMetadata.reference(metadata, legacy=True)
        original = self.series([1, 2, 3, 4, 5], 10, np.int64)
        batch = self.connection.batch()
        batch.add_set_members(database.INDEX, [packed])
        batch.set_range(metadata.data_key, 0, original.to_numpy().tobytes())
        batch.execute()
        self.client['legacy'] = self.series([8, 9], 12, np.int64)
        expected = original.copy()
        expected.iloc[2:4] = [8, 9]
        pd.testing.assert_frame_equal(self.client['legacy'], expected.to_frame())
        records = self.connection.set_members(database.INDEX)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0]), database.METADATA_SIZE)
        self.assertEqual(self.client.get_metadata('legacy')[0].id_, metadata.id_)
        del self.client['legacy']
        self.assertEqual(self.connection.set_members(database.INDEX), [])
        self.assertEqual(self.connection.get(metadata.data_key), b'')

    def test_custom_connection_batch_path_keeps_prepend_and_delete_hooks(
        self,
    ) -> None:
        original = self.series([3, 4, 5], 2)
        self.client['frame'] = original
        with (
            patch.object(self.connection, 'batch', wraps=self.connection.batch) as hook,
            patch.object(
                _native, 'write_columns', side_effect=AssertionError('bypassed')
            ),
            patch.object(
                _native, 'delete_columns', side_effect=AssertionError('bypassed')
            ),
        ):
            incoming = self.series([0, 1, 2], 0)
            self.client['frame'] = incoming
            expected = pd.concat([incoming, original.iloc[1:]]).asfreq('B')
            pd.testing.assert_frame_equal(self.client['frame'], expected.to_frame())
            del self.client['frame']
            self.assertGreaterEqual(hook.call_count, 3)
        with self.assertRaises(KeyError):
            self.client.get_metadata('frame')
