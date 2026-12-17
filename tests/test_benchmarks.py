import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

support = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / 'benchmarks' / '_support.py')
)
ReadOnlyConnection = support['ReadOnlyConnection']
ReadSnapshot = support['ReadSnapshot']
ReplayConnection = support['ReplayConnection']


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
