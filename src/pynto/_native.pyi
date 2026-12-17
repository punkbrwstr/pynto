import datetime
from collections.abc import Buffer

import numpy as np
from numpy.typing import NDArray

from .base import Column, Word
from .periods import Periodicity, Range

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

class Graph:
    def __init__(self, stack: list[Column], bindings: dict[str, object], /) -> None: ...
    def bounds(self) -> tuple[datetime.date, datetime.date, Periodicity] | None: ...
    def evaluate(
        self, range_: Range, /
    ) -> tuple[NDArray[np.float64], dict[str, int | float]]: ...
