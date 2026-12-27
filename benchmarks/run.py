"""Reproducible synthetic public-API benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _support import process_memory

import pynto as pt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workload', choices=['synthetic'], default='synthetic')
    parser.add_argument('--rows', type=int, default=252)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if args.rows < 1 or args.repeat < 1:
        parser.error('--rows and --repeat must be positive')

    length = max(args.rows, 4096) + 512
    frame = pd.DataFrame(
        np.random.default_rng(42).normal(size=(length, 32)),
        index=pt.Periodicity.B[:length].to_index(),
        columns=[f'x{i}' for i in range(32)],
    )
    samples = []
    for _ in range(args.repeat):
        memory_before = process_memory()
        started = time.perf_counter()
        word = pt.from_pandas(frame) + ~(pt.dup + pt.ravg(20) + pt.sub + pt.rzsc(60)) + pt.map
        built = time.perf_counter()
        evaluator = word.rows
        result = evaluator[-args.rows:]
        finished = time.perf_counter()
        samples.append({
            'factory_seconds': built - started,
            'evaluation_seconds': finished - built,
            'total_seconds': finished - started,
            'memory_before': memory_before,
            'memory_after': process_memory(),
        })

    columns = np.asarray(result.columns.astype(str), dtype=str)
    index = np.asarray(result.index.astype(str), dtype=str)
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as expected:
            np.testing.assert_array_equal(columns, expected['columns'])
            np.testing.assert_array_equal(index, expected['index'])
            np.testing.assert_allclose(result.to_numpy(), expected['values'], rtol=1e-9, atol=1e-11)
    if args.snapshot:
        np.savez_compressed(args.snapshot, columns=columns, index=index, values=result.to_numpy())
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
        'samples': samples,
        'median_seconds': statistics.median(sample['total_seconds'] for sample in samples),
        'first_call_seconds': samples[0]['total_seconds'],
        'warmed_median_seconds': statistics.median(sample['total_seconds'] for sample in samples[1:]) if len(samples) > 1 else None,
        'native_stats': getattr(evaluator, 'stats', {}),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
