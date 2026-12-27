from __future__ import annotations

import copy
import datetime
import re
import time
from collections.abc import Buffer
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from . import _native, database, words
from ._kernels import Kernel, handle_errors, rank_compatibility
from .base import (
    Bounds,
    Column,
    GroupShared,
    Quotation,
    ResampleMethod,
    SavedColumn,
    Shared,
    Word,
)
from .connection import _storage_error
from .periods import Period, Periodicity, Range, datelike

if TYPE_CHECKING:
    from .base import Evaluator

type Indexer = slice | int | str | datetime.date | datetime.datetime | Range


def array_view(
    owner: Buffer, rows: int, columns: int, offset: int
) -> NDArray[np.float64]:
    return np.ndarray(
        (rows, columns), dtype=np.float64, buffer=owner, offset=offset, order='F'
    )


def pandas_values(frame: pd.DataFrame) -> NDArray[np.float64]:
    return np.asarray(frame.to_numpy(dtype=np.float64, copy=False), dtype=np.float64)


def column_values(values: np.ndarray) -> NDArray[np.float64]:
    result = np.asarray(values, dtype=np.float64)
    return result[:, None] if result.ndim == 1 else result


def random_values(values: np.ndarray) -> None:
    values[:] = np.random.randn(values.shape[0])[:, None]


def input_ranges(
    column: Column, range_: Range, inputs: list[Column]
) -> list[Range | None]:
    from .base import _range_requests

    requests: list[tuple[Column, Range]] = []
    token = _range_requests.set(requests)
    column.range_ = range_
    try:
        column.set_input_range(inputs)
    finally:
        _range_requests.reset(token)
    return [input_.range_ for input_ in inputs]


def bounds_callback(
    column: Column, upstream: dict[Shared, Bounds | None]
) -> Bounds | None:
    from .base import _bounds_requests

    token = _bounds_requests.set(upstream)
    try:
        return column.get_bounds()
    finally:
        _bounds_requests.reset(token)


def compute_callback(column: Column) -> np.ndarray:
    from .base import _compute_requests

    token = _compute_requests.set(column)
    try:
        column.compute()
        return np.asarray(column.group_values, dtype=np.float64)
    finally:
        _compute_requests.reset(token)


_word_kinds: dict[type[Word], str] = {
    Word: 'noop',
    Quotation: 'quote',
    words.GeneratorWord: 'generator',
    words.RandomNormal: 'random',
    words.Timestamp: 'timestamp',
    words.PeriodOrdinal: 'ordinal',
    words.Daycount: 'daycount',
    words.YearFraction: 'yearfrac',
    words.Constant: 'constant',
    words.ConstantRange: 'constant',
    words.FromPandas: 'pandas',
    words.Saved: 'saved',
    words.Call: 'call',
    words.IfExists: 'ifexists',
    words.IfExistsElse: 'ifexistselse',
    words.IfHeaders: 'ifheaders',
    words.IfHeadersElse: 'ifheaderselse',
    words.Map: 'map',
    words.Repeat: 'repeat',
    words.HMap: 'hmap',
    words.Cleave: 'cleave',
    words.BoundWord: 'bound',
    words.Partial: 'partial',
    words.Compose: 'compose',
    words.Resample: 'resample',
    words.SetPeriodicity: 'period',
    words.SetStart: 'start',
    words.FillFirst: 'fillfirst',
    words.Fill: 'fill',
    words.FFill: 'ffill',
    words.Join: 'join',
    words.Reduction: 'reduction',
    words.Coalesce: 'coalesce',
    words.DivideByLast: 'divlast',
    words.SubtractLast: 'sublast',
    words.Rolling: 'rolling',
    words.RollingReduction: 'rolling_reduction',
    words.GroupOperator: 'group',
    words.Ntile: 'group',
    words.Roll: 'roll',
    words.Drop: 'drop',
    words.Reverse: 'reverse',
    words.Interleave: 'interleave',
    words.HSort: 'hsort',
    words.HeaderSet: 'hset',
    words.HeaderSetAll: 'hsetall',
    words.HeaderFormat: 'hformat',
    words.HeaderReplace: 'hreplace',
    words.HeaderApply: 'happly',
    words.HeaderIndex: 'hindex',
    words.HeaderAlphabetize: 'halpha',
}

_column_kinds: dict[type[Column], str] = {
    words.GeneratorColumn: 'generator',
    words.PandasColumn: 'pandas',
    SavedColumn: 'saved',
    words.PeriodicityColumn: 'period',
    words.StartColumn: 'start',
    words.FillFirstColumn: 'fillfirst',
    words.FillColumn: 'fill',
    words.FFillColumn: 'ffill',
    words.JoinColumn: 'join',
    words.ReductionColumn: 'reduction',
    words.CoalesceColumn: 'coalesce',
    words.DivideByLastColumn: 'divlast',
    words.SubtractLastColumn: 'sublast',
    words.RollingColumn: 'rolling',
    words.GroupOperatorColumn: 'kernel',
}
_saved_operate = words.Saved.operate


def plain_saved(word: Word) -> bool:
    return (
        type(word) is words.Saved
        and word.called
        and 'operate' not in vars(word)
        and type(word).operate is _saved_operate
        and word.slice_ == slice(-1, 0)
        and word.filters is None
        and not word.copy_selected
        and not word.inverse_selection
        and not word.discard_excluded
        and not word.raise_on_empty
    )


def prefetch_saved(
    db: database.Db, word: Word
) -> dict[str, list[database.Metadata]] | None:
    keys: dict[str, None] = {}
    current: Word | None = word
    while current is not None and plain_saved(current) and len(keys) < 512:
        assert isinstance(current, words.Saved)
        keys[current.key] = None
        current = current.next_
    metadata = database._prefetch_metadata(db, list(keys))
    if metadata is None:
        return None
    result = dict(zip(keys, metadata))

    # Only narrow this load when the very next word discards all nonmatches.
    # The normal selector still runs, including on any pre-existing stack.
    keep = word.next_
    if (
        type(keep) is Word
        and keep.name == 'keep'
        and keep.discard_excluded
        and not keep.inverse_selection
        and not keep.copy_selected
        and keep.filters
        and len(keep.filters) == 1
        and isinstance(keep.filters[0], str)
        and 'operate' not in vars(keep)
        and len(metadata[0]) > 1
    ):
        match = re.compile(keep.filters[0]).match
        selected = [
            md for md in metadata[0]
            if match(f'{md.col_header}${md.row_header}' if md.row_header else md.col_header)
        ]
        # An empty metadata list signals a missing database key to the builder.
        if selected:
            result[word.key] = selected
    return result


_bindings: dict[str, object] = {
    'word_kinds': _word_kinds,
    'word_operate_methods': {class_: class_.operate for class_ in _word_kinds},
    'word_build_stack': Word.build_stack,
    'get_quotations': words.Combinator.get_quotations,
    'alphabet_generator': words.HeaderAlphabetize.alphabet_generator,
    'prepare_pandas': words._prepare_pandas,
    'generators': {
        'constant': words.Constant.generate,
        'random': words.RandomNormal.generate,
        'timestamp': words.Timestamp.generate,
        'ordinal': words.PeriodOrdinal.generate,
        'daycount': words.Daycount.generate,
        'yearfrac': words.YearFraction.generate,
    },
    'classes': {
        name: getattr(words, name)
        for name in (
            'GeneratorColumn',
            'PandasColumn',
            'SavedColumn',
            'BoundWord',
            'PeriodicityColumn',
            'StartColumn',
            'FillFirstColumn',
            'FillColumn',
            'FFillColumn',
            'JoinColumn',
            'ReductionColumn',
            'CoalesceColumn',
            'DivideByLastColumn',
            'SubtractLastColumn',
            'RollingColumn',
            'GroupOperatorColumn',
        )
    },
    'Column': Column,
    'GroupShared': GroupShared,
    'Quotation': Quotation,
    'copy': copy.copy,
    'partial': partial,
    'constant_tag': 'constant',
    'compile': re.compile,
    'get_client': database.get_client,
    'native_source_store': database._native_source_store,
    'storage_error': _storage_error,
    'plain_saved': plain_saved,
    'prefetch_saved': prefetch_saved,
    'column_kinds': _column_kinds,
    'Kernel': Kernel,
    'Range': Range,
    'periods': {period.code: period for period in Periodicity},
    'resamplers': [None, *ResampleMethod],
    'column_bounds': Column.get_bounds,
    'saved_bounds': SavedColumn.get_bounds,
    'column_input_range': Column.set_input_range,
    'column_operate': Column.operate,
    'column_compute': Column.compute,
    'SavedColumn': SavedColumn,
    'date_fromordinal': datetime.date.fromordinal,
    'array_view': array_view,
    'pandas_values': pandas_values,
    'column_values': column_values,
    'random_values': random_values,
    'bounds_callback': bounds_callback,
    'input_ranges': input_ranges,
    'compute_callback': compute_callback,
    'handle_errors': handle_errors,
    'rank_compatibility': rank_compatibility,
    'perf_counter': time.perf_counter,
    'timestamp_scales': {
        period.code: {'s': 1.0, 'ms': 1e3, 'us': 1e6, 'ns': 1e9}[
            np.datetime_data(period[0:2].to_index().to_numpy(copy=False).dtype)[0]
        ]
        for period in Periodicity
    },
}
_bindings['column_methods'] = {
    class_: {
        name: getattr(class_, name)
        for name in ('compute', 'operate', 'get_bounds', 'set_input_range')
    }
    for class_ in _column_kinds
}


def build_stack(word: Word, stack: list[Column] | None = None) -> list[Column]:
    return _native.build_stack(word, stack, _bindings)


def operate_word(word: Word, stack: list[Column], kind: str) -> None:
    bindings = (
        _bindings | {'get_client': database.get_client}
        if kind == 'saved'
        else _bindings
    )
    _native.operate_word(word, stack, kind, bindings)


def word_quotations(word: Word) -> list[Word]:
    return _native.word_quotations(word, _bindings)


def generate(kind: str, range_: Range, values: np.ndarray, value: float = 0) -> None:
    _native.generate(kind, range_, values, _bindings, value)


def operate_column(column: Column, kind: str) -> None:
    if (
        kind == 'kernel'
        and isinstance(column, words.GroupOperatorColumn)
        and type(column.operation) is not Kernel
    ):
        data = column.input_values
        if column.ascending:
            column.operation(data, out=column.group_values)
        else:
            column.operation(data[::-1], out=column.group_values[::-1])
    elif (
        kind == 'reduction'
        and isinstance(column, words.ReductionColumn)
        and type(column.operation) is not Kernel
    ):
        inputs = column.input_values
        values = column.operation(inputs)[:, None]
        missing = np.all if column.ignore_nans else np.any
        values[missing(np.isnan(inputs), axis=1)] = np.nan
        column.values[:] = values
    elif (
        kind == 'rolling'
        and isinstance(column, words.RollingColumn)
        and type(column.operation) is not Kernel
    ):
        assert column.lookback is not None
        data = column.input_values
        mask = ~np.any(np.isnan(data), axis=1)
        idx = np.flatnonzero(mask)
        out = column.group_values
        if len(idx) >= column.window and np.any(idx >= column.lookback):
            start = np.flatnonzero(idx >= column.lookback)[0]
            values = column.operation(data[mask], column.window)[start:]
            if values.ndim == 1:
                values = values[:, None]
            out[(idx - column.lookback)[start:]] = values
            if not np.all(mask):
                idx = np.flatnonzero(~mask)
                if np.any(idx >= column.lookback):
                    start = np.flatnonzero(idx >= column.lookback)[0]
                    out[(idx - column.lookback)[start:]] = np.nan
        else:
            out[:] = np.nan
    elif (
        kind == 'ffill'
        and isinstance(column, words.FFillColumn)
        and column.lookback < 0
    ):
        data = column.input_values.ravel()
        idx = np.where(~np.isnan(data), np.arange(len(data)), 0)
        np.maximum.accumulate(idx, out=idx)
        column.values[:] = data[idx][column.lookback :][:, None]
        if column.leave_end and len(data) > idx.max() + 1:
            column.values[-(len(data) - idx.max() - 1) :] = np.nan
    else:
        _native.operate_column(column, kind, _bindings)


def resolve_range(key: Indexer, bounds: Bounds | None) -> Range:
    minimum, maximum, periodicity = bounds or (None, None, None)
    if isinstance(key, Range):
        return key
    if isinstance(key, datelike | int):
        period = (periodicity or Periodicity.B)[key]
        assert isinstance(period, Period)
        return period.to_range()
    if not isinstance(key, slice):
        raise TypeError('Unsupported indexer')
    start, stop, step = key.start, key.stop, key.step
    frequency = Periodicity[step] if step else periodicity or Periodicity.B
    if isinstance(start, int) and bounds is not None:
        start = frequency[bounds[1] if start < 0 else bounds[0]] + start
    if isinstance(stop, int) and bounds is not None:
        stop = frequency[bounds[1] if stop < 0 else bounds[0]] + stop
    result = frequency[start or minimum : stop or maximum]
    assert isinstance(result, Range)
    return result


def evaluate(evaluator: Evaluator, key: Indexer) -> pd.DataFrame | np.ndarray | None:
    started = time.perf_counter()
    stack = evaluator._stack
    if stack is None:
        stack = evaluator.word.build_stack()
    built = time.perf_counter()
    graph = _native.Graph(stack, _bindings)
    range_ = resolve_range(key, graph.bounds())
    planned = time.perf_counter()
    values, stats = graph.evaluate(range_)
    evaluated = time.perf_counter()
    stats['build_seconds'] = built - started
    stats['graph_seconds'] = planned - built
    evaluator.stats = stats
    result: pd.DataFrame | np.ndarray | None
    if not stack:
        result = None
    elif evaluator.values_only:
        result = values
    else:
        index = (
            range_.to_index()
            if len(range_)
            else pd.DatetimeIndex([], freq=range_.periodicity.offset_code)
        )
        result = pd.DataFrame(
            values, columns=[column.header for column in stack], index=index, copy=False
        )
    finished = time.perf_counter()
    stats['wrap_seconds'] = finished - evaluated
    stats['total_seconds'] = finished - started
    return result
