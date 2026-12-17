from __future__ import annotations

import operator
import warnings
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from . import _native

ELEMENT = 0
REDUCTION = 1
SCAN = 2
ROLLING = 3


class GroupOperation(Protocol):
    def __call__(self, inputs: np.ndarray, /, *, out: np.ndarray) -> object: ...


def rank_compatibility(
    source: np.ndarray, destination: np.ndarray, operation: str, argument: float
) -> None:
    # NumPy's default unstable tie ordering varies with its version and CPU dispatch.
    for row, output in zip(source, destination):
        valid = ~np.isnan(row)
        values = row[valid]
        order = values.argsort()
        if not np.any(values[order][1:] == values[order][:-1]):
            continue
        ranks = order.argsort().astype(np.float64)
        if operation == 'percentile':
            ranks /= len(ranks) - 1
        elif operation == 'ntile':
            ranks = ranks * argument // len(ranks) + 1
        output[valid] = ranks


def handle_errors(flags: int, operation: str) -> None:
    if not flags:
        return
    settings = np.geterr()
    for bit, policy, description in (
        (1, settings['divide'], 'divide by zero'),
        (2, settings['over'], 'overflow'),
        (4, settings['under'], 'underflow'),
        (8, settings['invalid'], 'invalid value'),
    ):
        if not flags & bit:
            continue
        message = f'{description} encountered in {operation}'
        if policy == 'raise':
            raise FloatingPointError(message)
        if policy == 'warn':
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        elif policy in ('call', 'log'):
            callback = np.geterrcall()
            if callback is None:
                raise NameError('Floating-point callback is not configured')
            if policy == 'call':
                if not callable(callback):
                    raise TypeError('Floating-point callback is not callable')
                callback(description, flags)
            else:
                writer = getattr(callback, 'write', None)
                if not callable(writer):
                    raise TypeError('Floating-point log target requires write()')
                writer(f'Warning: {message}\n')
        elif policy == 'print':
            print(f'Warning: {message}')


@dataclass(frozen=True, slots=True)
class Kernel:
    op: str
    mode: int = ELEMENT
    ignore_nans: bool = True
    argument: float = 1.0

    @property
    def spec(self) -> tuple[str, int, bool, float]:
        return self.op, self.mode, self.ignore_nans, self.argument

    def __call__(
        self, inputs: np.ndarray, window: int = 2, *, out: np.ndarray | None = None
    ) -> np.ndarray:
        source = np.asarray(inputs, dtype=np.float64)
        one_dimensional = source.ndim == 1
        if one_dimensional:
            source = source[:, None]
        if source.ndim != 2:
            raise ValueError(
                'Numerical operations require a one- or two-dimensional array'
            )
        reduce = self.mode == REDUCTION or self.op in ('cov', 'cor')
        columns = (
            1
            if reduce
            else source.shape[1] - 1
            if self.op in ('div_last', 'sub_last')
            else source.shape[1]
        )
        shape = (source.shape[0], columns)
        destination = (
            np.empty(shape, dtype=np.float64, order='F') if out is None else out
        )
        flags = _native.apply(
            self.op,
            self.mode,
            source,
            destination,
            operator.index(window),
            self.ignore_nans,
            True,
            self.argument,
        )
        if flags & 16:
            rank_compatibility(source, destination, self.op, self.argument)
        handle_errors(flags & 15, self.op)
        if out is not None:
            return out
        return destination[:, 0] if reduce or one_dimensional else destination
