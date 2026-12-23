"""Reproducible public-API benchmarks; Redis is read-only in this runner."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from _support import (
    ReadOnlyConnection,
    ReadSnapshot,
    ReplayConnection,
    SQLiteReplay,
    native_redis_metrics,
    process_memory,
)

import pynto as pt
from pynto import database


def _no_download(*args, **kwargs):
    raise RuntimeError('Benchmarks must use stored data, not download market data')


def _labels(index: pd.Index) -> np.ndarray:
    labels = (
        [str(label) for label in index]
        if isinstance(index, pd.MultiIndex)
        else index.astype(str)
    )
    return np.asarray(labels, dtype=str)


def _workload(name: str, ingen_src: Path | None, rows: int):
    if name == 'synthetic':
        frame = pd.DataFrame(
            np.random.default_rng(42).normal(size=(max(rows, 4096) + 512, 32)),
            index=pt.Periodicity.B[: max(rows, 4096) + 512].to_index(),
            columns=[f'x{i}' for i in range(32)],
        )
        return (
            lambda: (
                pt.from_pandas(frame)
                + ~(pt.dup + pt.ravg(20) + pt.sub + pt.rzsc(60))
                + pt.map
            ),
            None,
        )
    if ingen_src is None:
        raise ValueError('--ingen-src is required for Ingen benchmarks')
    sys.path.insert(0, str(ingen_src.resolve()))
    source = importlib.import_module('ingen.source')
    for provider in source.Source:
        for method in (
            'download_figi',
            'download_static',
            'download_history',
            'download_index',
        ):
            setattr(provider.client_class, method, _no_download)
    if name == 'amova':
        return importlib.import_module(
            'ingen.libraries.amova'
        ).amova_port_valuation, None
    model = importlib.import_module('ingen.libraries.models.ma_macro_v2312b')
    scope = None
    if name in ('macro-eco', 'macro-assets', 'macro-forecast'):
        full = model.range_func()
        scope = pt.Range(max(full.start, full.stop - rows), full.stop, full.periodicity)
        model.range_func = lambda: scope
    return {
        'macro-inputs': model.country_exog_inputs,
        'macro-country': model.country_exogs,
        'macro-eco': model.eco_exog,
        'macro-assets': model.asset_exogs,
        'macro-forecast': model.build_forecast,
    }[name], scope


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--workload',
        choices=(
            'synthetic',
            'amova',
            'macro-inputs',
            'macro-country',
            'macro-eco',
            'macro-assets',
            'macro-forecast',
        ),
        default='synthetic',
    )
    parser.add_argument('--ingen-src', type=Path)
    parser.add_argument('--rows', type=int, default=252)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--compare-report', type=Path)
    reads = parser.add_mutually_exclusive_group()
    reads.add_argument('--record-reads', type=Path)
    reads.add_argument('--replay-reads', type=Path)
    reads.add_argument('--replay-sqlite', type=Path)
    reads.add_argument('--native-redis', action='store_true')
    args = parser.parse_args()
    if args.rows < 1 or args.repeat < 1:
        parser.error('--rows and --repeat must be positive')
    if args.record_reads and args.repeat != 1:
        parser.error('Capture with --repeat 1; benchmark using --replay-reads')
    if args.native_redis and args.workload == 'synthetic':
        parser.error('--native-redis requires an Ingen database workload')
    if args.native_redis and args.compare_report:
        parser.error('Live native Redis has no captured metadata fingerprint')
    if (
        args.workload != 'synthetic'
        and not args.replay_reads
        and not args.replay_sqlite
        and not any(
            os.environ.get(key) for key in ('PYNTO_REDIS_HOST', 'PYNTO_REDIS_PATH')
        )
    ):
        parser.error('Live benchmarks require Redis connection environment settings')

    client = database.get_client() if args.workload != 'synthetic' else None
    original_connection = client.connection if client is not None else None
    capture = ReadSnapshot() if args.record_reads else None
    samples = []
    stats = {}
    evaluations = []
    getitem = pt.base.Evaluator.__getitem__
    scope = None

    def evaluate(evaluator, key):
        if scope is not None and isinstance(key, slice) and key == slice(None):
            key = scope
        before = time.perf_counter()
        result = getitem(evaluator, key)
        evaluations.append(
            {
                'wall_seconds': time.perf_counter() - before,
                **getattr(evaluator, 'stats', {}),
            }
        )
        return result

    with ExitStack() as cleanup:
        if args.replay_sqlite:
            replay = cleanup.enter_context(
                SQLiteReplay(ReadSnapshot.load(args.replay_sqlite))
            )
            connection = replay.metrics
            database_connection = replay.database_connection
            io_mode = (
                'native-sqlite-replay' if replay.native else 'python-sqlite-replay'
            )
        elif args.native_redis:
            connection = native_redis_metrics(original_connection)
            database_connection = connection.database_connection
            cleanup.callback(database_connection.close)
            io_mode = 'native-redis-live'
        else:
            replay = (
                ReplayConnection(ReadSnapshot.load(args.replay_reads))
                if args.replay_reads
                else original_connection
            )
            connection = ReadOnlyConnection(replay, snapshot=capture)
            database_connection = connection
            io_mode = (
                'replay' if args.replay_reads else 'capture' if capture else 'live'
            )
        if client is not None:
            client.connection = database_connection
            cleanup.callback(setattr, client, 'connection', original_connection)
        started = time.perf_counter()
        factory, scope = _workload(args.workload, args.ingen_src, args.rows)
        imports_seconds = time.perf_counter() - started
        with patch.object(pt.base.Evaluator, '__getitem__', evaluate):
            for _ in range(args.repeat):
                np.random.seed(0)
                connection.reset_metrics()
                evaluations.clear()
                memory_before = process_memory()
                started = time.perf_counter()
                value = factory()
                built = time.perf_counter()
                if isinstance(value, pt.Word):
                    evaluator = value.rows
                    result = evaluator[-args.rows :]
                    stats = getattr(evaluator, 'stats', {})
                else:
                    result = value
                finished = time.perf_counter()
                samples.append(
                    {
                        'factory_seconds': built - started,
                        'evaluation_seconds': finished - built,
                        'total_seconds': finished - started,
                        'evaluations': list(evaluations),
                        'database': connection.metrics(),
                        'memory_before': memory_before,
                        'memory_after': process_memory(),
                    }
                )
    if capture is not None:
        capture.save(args.record_reads)
    if not isinstance(result, pd.DataFrame):
        raise TypeError(f'Expected a DataFrame, got {type(result).__name__}')
    if args.compare_report:
        expected_report = json.loads(args.compare_report.read_text(encoding='utf-8'))
        if connection.fingerprint() != expected_report['metadata_sha256']:
            raise RuntimeError('Baseline and native database metadata versions differ')
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as expected:
            np.testing.assert_array_equal(_labels(result.columns), expected['columns'])
            np.testing.assert_array_equal(_labels(result.index), expected['index'])
            np.testing.assert_allclose(
                result.to_numpy(), expected['values'], rtol=1e-9, atol=1e-11
            )
    if args.snapshot:
        np.savez_compressed(
            args.snapshot,
            values=result.to_numpy(),
            columns=_labels(result.columns),
            index=_labels(result.index),
        )
    report = {
        'workload': args.workload,
        'requested_rows': args.rows,
        'shape': list(result.shape),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'pynto_path': pt.__file__,
        'compiler': platform.python_compiler(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'scope': str(scope)
        if scope is not None
        else f'last {args.rows} source periods',
        'metadata_sha256': connection.fingerprint(),
        'metadata_queries': len(connection.versions)
        if connection.versions is not None
        else None,
        'io_mode': io_mode,
        'storage_versions': getattr(
            getattr(pt, '_native', None), 'storage_versions', None
        ),
        'imports_seconds': imports_seconds,
        'samples': samples,
        'median_seconds': statistics.median(
            sample['total_seconds'] for sample in samples
        ),
        'first_call_seconds': samples[0]['total_seconds'],
        'warmed_median_seconds': statistics.median(
            sample['total_seconds'] for sample in samples[1:]
        )
        if len(samples) > 1
        else None,
        'native_stats': stats,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
