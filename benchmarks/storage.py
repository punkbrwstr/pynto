"""Namespaced synthetic storage benchmarks; never clears an existing database."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
from _support import NativeReadMetrics, ReadOnlyConnection, _prefix_read

import pynto
from pynto import _native, database
from pynto.connection import RedisConnection, SQLiteConnection


def _metadata_phases(client, keys, native):
    started = time.perf_counter()
    if native:
        prefixes, plans = _native.metadata_queries(keys)
        planned = time.perf_counter()
        responses = []
        for offset in range(0, len(prefixes), 512):
            responses.extend(
                client.connection._execute(
                    [
                        _prefix_read(database.INDEX, p)
                        for p in prefixes[offset : offset + 512]
                    ],
                    views=True,
                )
            )
        fetched = time.perf_counter()
        result = _native.metadata_select(
            keys, plans, prefixes, responses, database.Metadata._from_native
        )
    else:
        prefixes = [client.make_safe(*client.split_key(key)) for key in keys]
        planned = time.perf_counter()
        responses = [
            client.connection.set_members_by_prefix(database.INDEX, prefix)
            for prefix in prefixes
        ]
        fetched = time.perf_counter()
        result = [
            sorted(map(database.Metadata.unpack, response), key=lambda md: md.ordinal)
            for response in responses
        ]
    finished = time.perf_counter()
    assert len(result) == len(keys) and all(len(group) == 1 for group in result)
    return {
        'planning_seconds': planned - started,
        'query_seconds': fetched - planned,
        'decode_facade_seconds': finished - fetched,
        'total_seconds': finished - started,
        'queries': len(prefixes),
    }


def _measure(function, check, repeat, metrics):
    samples = []
    for _ in range(repeat):
        if metrics is not None:
            metrics.reset_metrics()
        started = time.perf_counter()
        value = function()
        elapsed = time.perf_counter() - started
        counters = metrics.metrics() if metrics is not None else None
        check(value)
        samples.append({'seconds': elapsed, 'database': counters})
        del value
    return {
        'first_seconds': samples[0]['seconds'],
        'median_seconds': statistics.median(sample['seconds'] for sample in samples),
        'warmed_median_seconds': statistics.median(
            sample['seconds'] for sample in samples[1:]
        )
        if len(samples) > 1
        else None,
        'samples': samples,
    }


def _hash_reads(connection, keys):
    batch = connection.pipeline()
    if getattr(batch, 'hgetall', None) is None:
        return [connection.hgetall(key) for key in keys]
    for key in keys:
        batch.hgetall(key)
    return batch.execute()


def _cleanup(connection, frame_key, hashes):
    records = connection.set_members_by_prefix(database.INDEX, frame_key)
    batch = connection.batch()
    data_keys = []
    for record in records:
        metadata = database.Metadata.unpack(record)
        if metadata.key == frame_key:
            data_keys.append(metadata.data_key)
            batch.delete(metadata.data_key)
            batch.remove_set_members(database.INDEX, record)
    for key in hashes:
        if isinstance(connection, RedisConnection):
            batch.delete(key)
        else:
            connection.delete(key)
    batch.execute()
    if connection.set_members_by_prefix(database.INDEX, frame_key):
        raise RuntimeError('Synthetic metadata cleanup failed')
    if isinstance(connection, RedisConnection):
        if connection.exists(*data_keys, *hashes):
            raise RuntimeError('Synthetic Redis key cleanup failed')
    else:
        batch = connection.batch()
        for key in data_keys:
            batch.get_range(key, 0, 0)
        if any(batch.execute()) or any(connection.hgetall(key) for key in hashes):
            raise RuntimeError('Synthetic SQLite key cleanup failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('sqlite', 'redis'), default='sqlite')
    parser.add_argument('--columns', type=int, default=256)
    parser.add_argument('--rows', type=int, default=2048)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.columns, args.rows, args.repeat) < 1:
        parser.error('Rows, columns and repeats must be positive')
    namespace = '__pynto_storage_bench_' + uuid.uuid4().hex
    print(f'Benchmark namespace: {namespace}', file=sys.stderr, flush=True)
    frame_key = namespace + ':frame'
    hash_keys = [f'{namespace}:hash:{i}' for i in range(args.columns)]
    with ExitStack() as cleanup:
        if args.backend == 'sqlite':
            directory = cleanup.enter_context(
                tempfile.TemporaryDirectory(prefix='pynto-storage-')
            )
            raw = SQLiteConnection(Path(directory, 'benchmark.sqlite3'))
        else:
            raw = RedisConnection(**database._redis_kwargs_from_env())
        cleanup.callback(raw.close)
        cleanup.callback(_cleanup, raw, frame_key, hash_keys)
        client = database.Db(connection=raw)
        native = hasattr(_native, 'SQLiteStore')
        if native and raw.transport not in ('native-hiredis', 'native-sqlite'):
            raise ValueError('Native storage benchmarks require a native transport')
        native_metrics = NativeReadMetrics(raw) if native else None
        columns = [f'c{i}' for i in range(args.columns)]
        values = np.asfortranarray(
            np.arange(args.rows * args.columns, dtype=np.float64).reshape(
                (args.rows, args.columns), order='F'
            )
            / 100
        )
        frame = pd.DataFrame(
            values, index=pynto.Periodicity.B[: args.rows].to_index(), columns=columns
        )
        client[frame_key] = frame
        batch = raw.batch()
        for key in hash_keys:
            batch.hmset(key, {'field': 'value'})
        batch.execute()
        report = {
            'backend': args.backend,
            'namespace': namespace,
            'implementation': 'native' if native else 'python',
            'pynto_path': pynto.__file__,
            'shape': list(frame.shape),
            'data_bytes': values.nbytes,
            'storage_versions': getattr(_native, 'storage_versions', None),
        }

        def write():
            client[frame_key] = frame

        report['write_upsert'] = _measure(
            write, lambda _: None, args.repeat, native_metrics
        )
        metrics = native_metrics if native else ReadOnlyConnection(raw)
        if not native:
            client.connection = metrics
        keys = [f'{frame_key}#{column}' for column in columns]
        keys += keys[:16]
        getter = getattr(client, 'get_metadata_many', None)

        def metadata():
            return (
                getter(keys) if getter else [client.get_metadata(key) for key in keys]
            )

        def check_metadata(groups):
            assert [group[0].col_header for group in groups] == columns + columns[:16]
            assert groups[0][0] is not groups[args.columns][0]

        report['metadata_many'] = _measure(
            metadata, check_metadata, args.repeat, metrics
        )
        report['metadata_phases'] = _metadata_phases(client, keys, native)
        report['read_frame'] = _measure(
            lambda: client[frame_key],
            lambda value: pd.testing.assert_frame_equal(value, frame),
            args.repeat,
            metrics,
        )
        report['read_column'] = _measure(
            lambda: client[f'{frame_key}#{columns[0]}'],
            lambda value: pd.testing.assert_frame_equal(value, frame.iloc[:, :1]),
            args.repeat,
            metrics,
        )

        def check_hashes(result):
            assert result == [{b'field': b'value'}] * len(hash_keys)

        report['hash_many'] = _measure(
            lambda: _hash_reads(client.connection, hash_keys),
            check_hashes,
            args.repeat,
            metrics,
        )
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
