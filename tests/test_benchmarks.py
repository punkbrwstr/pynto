import json
import runpy
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import pynto
from pynto import database
from pynto.database import DataType, Metadata
from pynto.periods import Periodicity

support = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / 'benchmarks' / '_support.py')
)
ReadOnlyConnection = support['ReadOnlyConnection']
ReadSnapshot = support['ReadSnapshot']
ReplayConnection = support['ReplayConnection']
SQLiteReplay = support['SQLiteReplay']


class TestReadOnlyBenchmarks(unittest.TestCase):
    def test_pipeline_reads_preserve_chaining_and_record_responses(self):
        source = Mock()
        pipeline = source.pipeline.return_value
        pipeline.hmget.return_value = pipeline
        pipeline.execute.return_value = [[b'value']]
        connection = ReadOnlyConnection(source)
        proxy = connection.pipeline()
        result = proxy.hmget('metadata', ['field']).execute()
        self.assertEqual(result, [[b'value']])
        self.assertEqual(connection.metrics()['commands'], {'hmget': 1})
        pipeline.hmget.assert_called_once_with('metadata', ['field'])

    def test_direct_and_batched_writes_are_rejected_before_submission(self):
        source = Mock()
        connection = ReadOnlyConnection(source)
        with self.assertRaisesRegex(RuntimeError, 'does not permit'):
            connection.set('key', b'value')
        source.set.assert_not_called()
        for method in ('pipeline', 'batch'):
            with self.subTest(method=method):
                proxy = getattr(connection, method)()
                with self.assertRaisesRegex(RuntimeError, 'does not permit'):
                    proxy.hset('key', 'field', b'value')
                getattr(source, method).return_value.hset.assert_not_called()

    def test_binary_reads_replay_without_network_or_mutable_result_aliases(self):
        source = Mock()
        source.hmget.return_value = [b'original', None]
        source.batch.return_value.execute.return_value = [b'\0\xffbinary']
        snapshot = ReadSnapshot()
        connection = ReadOnlyConnection(source, snapshot=snapshot)
        response = connection.hmget('metadata', ['first', 'missing'])
        batch = connection.batch()
        batch.get_range(b'data', 0, 7)
        batch.execute()
        response[0] = b'mutated'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reads.json'
            snapshot.save(path)
            replay = ReadOnlyConnection(ReplayConnection(ReadSnapshot.load(path)))
        first = replay.hmget('metadata', ['first', 'missing'])
        first[0] = b'mutated'
        self.assertEqual(
            replay.hmget('metadata', ['first', 'missing']), [b'original', None]
        )
        batch = replay.batch()
        batch.get_range(b'data', 0, 7)
        self.assertEqual(batch.execute(), [b'\0\xffbinary'])
        with self.assertRaisesRegex(KeyError, 'No captured response'):
            replay.get(b'uncaptured')
        with self.assertRaisesRegex(RuntimeError, 'does not permit'):
            replay.hset('metadata', 'field', b'value')

    def test_capture_rejects_changing_source_values(self):
        snapshot = ReadSnapshot()
        snapshot.record('get_range', (b'data', 0, 7), {}, b'first')
        with self.assertRaisesRegex(RuntimeError, 'changed during read capture'):
            snapshot.record('get_range', (b'data', 0, 7), {}, b'changed')

    def test_native_sqlite_replay_preserves_fast_paths_and_strict_read_guards(self):
        md = Metadata(100, 102, Periodicity.B, DataType.F, 'frame', 0, 'value', '')
        snapshot = ReadSnapshot()
        prefix = 'frame'.ljust(96, '\0') + 'value'.ljust(64, '\0')
        snapshot.record('set_members_by_prefix', ('p2m', prefix), {}, [md.pack(True)])
        snapshot.record('set_members', ('p2m',), {}, [md.pack(True)])
        snapshot.record(
            'get_range', (md.data_key, 0, 15), {}, np.array([1.0, 2.0]).tobytes()
        )
        snapshot.record('hgetall', ('hash',), {}, {b'field': b'value'})
        snapshot.record('hmget', ('hash', ['field', 'missing']), {}, [b'value', None])
        with SQLiteReplay(snapshot) as replay:
            self.assertTrue(replay.native)
            client = database.Db(connection=replay.database_connection)
            self.assertEqual(client.keys(), ['frame'])
            replay.metrics.reset_metrics()
            with patch.object(database, '_CLIENT', client):
                evaluator = pynto.load('frame#value').rows
                result = evaluator[Periodicity.B[100:102]]
            self.assertEqual(evaluator.stats['native_storage_requests'], 1)
            self.assertGreater(replay.metrics.metrics()['commands'], 0)
            with self.assertRaisesRegex(KeyError, 'Uncaptured native read'):
                client['frame#value', 100:101]
            with self.assertRaisesRegex(sqlite3.OperationalError, 'READONLY'):
                client['frame#value'] = result
            self.assertEqual(
                replay.database_connection.hgetall('hash'), {b'field': b'value'}
            )
        np.testing.assert_array_equal(result.to_numpy(), [[1.0], [2.0]])

    def test_native_sqlite_replay_does_not_expose_seeded_gaps(self):
        snapshot = ReadSnapshot()
        snapshot.record('get_range', (b'data', 0, 1), {}, b'ab')
        snapshot.record('get_range', (b'data', 4, 5), {}, b'ef')
        with SQLiteReplay(snapshot) as replay:
            batch = replay.database_connection.batch()
            batch.get_range(b'data', 2, 3)
            with self.assertRaisesRegex(KeyError, 'Uncaptured native read'):
                batch.execute()
        snapshot.record('get_range', (b'data', 1, 4), {}, b'xxxx')
        with (
            self.assertRaisesRegex(ValueError, 'Inconsistent overlapping'),
            SQLiteReplay(snapshot),
        ):
            self.fail('Inconsistent capture was accepted')

    def test_format_one_stays_replayable_but_cannot_seed_native_storage(self):
        snapshot = ReadSnapshot()
        snapshot.record('hgetall', ('hash',), {}, {b'field': b'value'})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, 'old.json')
            path.write_text(
                json.dumps({'format': 1, 'responses': snapshot.responses}),
                encoding='utf-8',
            )
            old = ReadSnapshot.load(path)
        batch = ReplayConnection(old).batch()
        batch.hgetall('hash')
        self.assertEqual(batch.execute(), [{b'field': b'value'}])
        with self.assertRaisesRegex(ValueError, 'format 2'), SQLiteReplay(old):
            self.fail('Format one capture lacks commands for seeding')
