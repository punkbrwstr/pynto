from __future__ import annotations

import datetime
import logging
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .vocabulary import Vocabulary
from . import _native
from ._kernels import GroupOperation
from .base import (
    Column,
    Quotation,
    ResampleMethod,
    Word,
)
from .base import GroupShared as GroupShared
from .base import SavedColumn as SavedColumn
from .base import resample as resample
from .periods import Periodicity, Range, datelike

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)

type Generator = Callable[[Range, np.ndarray], None]


def _operate_word(word: Word, stack: list[Column], kind: str) -> None:
    from ._engine import operate_word

    operate_word(word, stack, kind)


def _operate_column(column: Column, kind: str) -> None:
    from ._engine import operate_column

    operate_column(column, kind)


def _generate(kind: str, range_: Range, values: np.ndarray, value: float = 0) -> None:
    from ._engine import generate

    generate(kind, range_, values, value)


def _prepare_pandas(pandas: pd.DataFrame) -> None:
    index = cast(pd.DatetimeIndex, pandas.index)
    if index.freq is None:
        freq = pd.infer_freq(index)
        if freq is not None:
            pandas.index = pd.DatetimeIndex(index, freq=freq)


# Generator words
class GeneratorWord(Word):
    def __init__(self, name: str, vocab: Vocabulary, generator: Generator):
        self.generator = generator
        super().__init__(name, vocab, slice(-1, 0))

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'generator')


@dataclass(kw_only=True, eq=False)
class GeneratorColumn(Column):
    generator: Generator

    def operate(self) -> None:
        assert self.range_ is not None
        self.generator(self.range_, self.values)


class RandomNormal(GeneratorWord):
    @staticmethod
    def generate(range_: Range, values: np.ndarray) -> None:
        values[:] = np.random.randn(len(range_))[:, None]

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, self.generate)


class Timestamp(GeneratorWord):
    @staticmethod
    def generate(range_: Range, values: np.ndarray) -> None:
        if range_.periodicity is Periodicity.H:
            values[:] = range_.to_index().view('int').astype(np.float64)[:, None]  # type: ignore[call-overload]
        else:
            _generate('timestamp', range_, values)

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, self.generate)


class PeriodOrdinal(GeneratorWord):
    @staticmethod
    def generate(range_: Range, values: np.ndarray) -> None:
        _generate('ordinal', range_, values)

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, self.generate)


class Daycount(GeneratorWord):
    @staticmethod
    def generate(range_: Range, values: np.ndarray) -> None:
        _generate('daycount', range_, values)

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, self.generate)


class YearFraction(GeneratorWord):
    @staticmethod
    def generate(range_: Range, values: np.ndarray) -> None:
        _generate('yearfrac', range_, values)

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, self.generate)


class Constant(GeneratorWord):
    @staticmethod
    def generate(constant: float, range_: Range, values: np.ndarray) -> None:
        _generate('constant', range_, values, constant)

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, self.generate)  # type: ignore[arg-type]

    def __call__(self, *values: float) -> Word:
        self.constants = values
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'constant')


class ConstantRange(Constant):
    def __call__(self, n: int) -> Word:  # type: ignore[override]
        return super().__call__(*range(n))


@dataclass(kw_only=True, eq=False)
class PandasColumn(Column):
    pandas: pd.DataFrame
    round_: bool
    pandas_range: Range | None = None

    def __post_init__(self):
        super().__post_init__()
        self.pandas_range = Range.from_index(self.pandas.index)  # type: ignore[arg-type]

    def get_bounds(self) -> tuple[datetime.date, datetime.date, Periodicity] | None:
        assert self.pandas_range is not None
        return (
            self.pandas_range[0][-1],
            self.pandas_range.expand()[-1][-1],
            self.pandas_range.periodicity,
        )

    def operate(self) -> None:
        _operate_column(self, 'pandas')


class FromPandas(Word):
    pandas: pd.DataFrame
    round_: bool

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(-1, 0))

    def __call__(self, pandas: pd.DataFrame | pd.Series, round_: bool = False) -> Word:
        if isinstance(pandas, pd.Series):
            self.pandas = pandas.to_frame()
        else:
            self.pandas = pandas
        _prepare_pandas(self.pandas)
        self.round_ = round_
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'pandas')


class Saved(Word):
    key: str

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(-1, 0))

    def __call__(self, key: str) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'saved')


# Quotation / combinator words


class Combinator(Word):
    def __init__(
        self,
        name: str,
        vocab: Vocabulary,
        slice_: slice = slice(None),
        num_quotations: int = 1,
    ):
        self.num_quotations = num_quotations
        super().__init__(name, vocab, slice_)

    def get_quotations(self) -> list[Word]:
        from ._engine import word_quotations

        return word_quotations(self)


class Call(Combinator):
    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'call')


class IfExists(Combinator):
    count: int

    def __call__(self, count: int = 1) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'ifexists')


class IfExistsElse(Combinator):
    count: int

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, num_quotations=2)

    def __call__(self, count: int = 1) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'ifexistselse')


class IfHeaders(Combinator):
    predicate: Callable[[list[str]], bool]

    def __call__(self, predicate: Callable[[list[str]], bool]) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'ifheaders')


class IfHeadersElse(Combinator):
    predicate: Callable[[list[str]], bool]

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, num_quotations=2)

    def __call__(self, predicate: Callable[[list[str]], bool]) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'ifheaderselse')


class Map(Combinator):
    def __call__(self, every: int | None = None) -> Word:
        if every is not None or not self.called:
            self.every = 1 if every is None else every
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'map')


class Repeat(Combinator):
    def __call__(self, times: int = 2) -> Word:
        self.times = times
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'repeat')


class HMap(Combinator):
    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'hmap')


class Cleave(Combinator):
    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, num_quotations=-1)

    def __call__(self, num_quotations: int = -1) -> Word:
        self.num_quotations = num_quotations
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'cleave')


class BoundWord(Word):
    def __init__(self, vocab: Vocabulary, bound: list[Column]):
        self.bound = bound
        self.operate_count = 0
        super().__init__('bound', vocab)

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'bound')


class Partial(Quotation, Combinator):
    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(-1, None))

    def __add__(self, other: Word | int | float, copy_addend: bool = True) -> Word:
        return Word.__add__(self, other, copy_addend)

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'partial')


class Compose(Quotation, Combinator):
    def __init__(self, name: str, vocab: Vocabulary):
        Combinator.__init__(self, name, vocab, num_quotations=2)

    def __call__(self, num_quotations: int = 2) -> Word:
        self.num_quotations = num_quotations
        return super().__call__()

    def __add__(self, other: Word | int | float, copy_addend: bool = True) -> Word:
        return Word.__add__(self, other, copy_addend)

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'compose')


class Resample(Word):
    def __init__(self, name: str, vocab: Vocabulary, method: ResampleMethod):
        self.method = method
        super().__init__(name, vocab)

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'resample')


@dataclass(kw_only=True, eq=False)
class PeriodicityColumn(Column):
    periodicity: Periodicity

    def get_bounds(self) -> tuple[datetime.date, datetime.date, Periodicity] | None:
        bounds = super().get_bounds()
        if bounds is None:
            return None
        return bounds[0], bounds[1], self.periodicity

    def set_input_range(self, inputs: list[Column]) -> None:
        assert self.range_ is not None
        inputs[0].set_range(self.range_.change_periodicity(self.periodicity))

    def operate(self) -> None:
        _operate_column(self, 'period')


class SetPeriodicity(Word):
    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(-1, None))

    def __call__(self, periodicity: str | Periodicity) -> Word:
        if isinstance(periodicity, str):
            self.periodicity = Periodicity[periodicity]
        else:
            self.periodicity = periodicity
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'period')


@dataclass(kw_only=True, eq=False)
class StartColumn(Column):
    start: datelike | int
    offset: int | None = None

    def get_bounds(self) -> tuple[datetime.date, datetime.date, Periodicity] | None:
        bounds = super().get_bounds()
        if bounds is None or isinstance(self.start, int):
            return bounds
        start = bounds[2][self.start]
        return start[-1], bounds[1], bounds[2]

    def set_input_range(self, inputs: list[Column]) -> None:
        assert self.range_ is not None
        if isinstance(self.start, int):
            self.offset = self.start
        else:
            self.offset = (
                self.range_.periodicity[self.start].ordinal - self.range_.start
            )
        input_range = Range(
            self.range_.start + self.offset, self.range_.stop, self.range_.periodicity
        )
        for col in inputs:
            col.set_range(input_range)

    def operate(self) -> None:
        _operate_column(self, 'start')


class SetStart(Word):
    start: datelike | int

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(-1, None))

    def __call__(self, start: datelike | int) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'start')


@dataclass(kw_only=True, eq=False)
class FillFirstColumn(Column):
    lookback: int

    def set_input_range(self, inputs: list[Column]) -> None:
        assert self.range_ is not None
        self.lookback = -abs(self.lookback)
        input_range = self.range_.expand(self.lookback)
        for col in inputs:
            col.set_range(input_range)

    def operate(self) -> None:
        _operate_column(self, 'fillfirst')


class FillFirst(Word):
    lookback: int

    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(-1, None))

    def __call__(self, lookback: int = 5) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'fillfirst')


@dataclass(kw_only=True, eq=False)
class FillColumn(Column):
    value: float

    def operate(self) -> None:
        _operate_column(self, 'fill')


class Fill(Word):
    value: float

    def __call__(self, value: float) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'fill')


@dataclass(kw_only=True, eq=False)
class FFillColumn(Column):
    lookback: int
    leave_end: bool

    def set_input_range(self, inputs: list[Column]) -> None:
        assert self.range_ is not None
        input_range = self.range_.expand(int(-self.lookback))
        for col in inputs:
            col.set_range(input_range)

    def operate(self) -> None:
        _operate_column(self, 'ffill')


class FFill(Word):
    lookback: int
    leave_end: bool

    def __call__(self, lookback: int = 10, leave_end: bool = True) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'ffill')


@dataclass(kw_only=True, eq=False)
class JoinColumn(Column):
    date: datelike

    def set_input_range(self, inputs: list[Column]) -> None:
        assert self.range_ is not None
        r = self.range_
        cutover_index = r.periodicity[self.date].ordinal
        if r.stop <= cutover_index:
            inputs[0].set_range(r)
        elif r.start >= cutover_index:
            inputs[-1].set_range(r)
        else:
            inputs[0].set_range(Range(r.start, cutover_index, r.periodicity))
            inputs[1].set_range(Range(cutover_index, r.stop, r.periodicity))

    def operate(self) -> None:
        _operate_column(self, 'join')


class Join(Word):
    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice_=slice(-2, None))

    def __call__(self, date: datelike) -> Word:
        self.date = date
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'join')


@dataclass(kw_only=True, eq=False)
class ReductionColumn(Column):
    operation: Callable[[np.ndarray], np.ndarray]
    ignore_nans: bool

    def operate(self) -> None:
        _operate_column(self, 'reduction')


class Reduction(Word):
    ignore_nans: bool

    def __init__(
        self,
        name: str,
        vocab: Vocabulary,
        operation: Callable[[np.ndarray], np.ndarray],
    ):
        self.operation = operation
        super().__init__(name, vocab, slice(-2, None))

    def __call__(self, ignore_nans: bool = False) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'reduction')


@dataclass(kw_only=True, eq=False)
class CoalesceColumn(Column):
    def operate(self) -> None:
        _operate_column(self, 'coalesce')


class Coalesce(Word):
    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(None))

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'coalesce')


@dataclass(kw_only=True, eq=False)
class DivideByLastColumn(Column):
    def operate(self) -> None:
        _operate_column(self, 'divlast')

    @property
    def inputs(self) -> list[Column]:
        return super().inputs if self.shared.open_inputs else []


class DivideByLast(Word):
    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(None))

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'divlast')


@dataclass(kw_only=True, eq=False)
class SubtractLastColumn(DivideByLastColumn):
    def operate(self) -> None:
        _operate_column(self, 'sublast')


class SubtractLast(Word):
    def __init__(self, name: str, vocab: Vocabulary):
        super().__init__(name, vocab, slice(None))

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'sublast')


@dataclass(kw_only=True, eq=False)
class RollingColumn(Column):
    operation: Callable[[np.ndarray, int], np.ndarray]
    window: int
    reduction: bool = False
    lookback: int | None = None

    def set_input_range(self, inputs: list[Column]) -> None:
        assert self.range_ is not None
        self.lookback = max(5, int(self.window * 1.25))
        input_range = self.range_.expand(-self.lookback)
        for col in inputs:
            col.set_range(input_range)

    def operate(self) -> None:
        _operate_column(self, 'rolling')


class Rolling(Word):
    window: int

    def __init__(
        self,
        name: str,
        vocab: Vocabulary,
        operation: Callable[[np.ndarray, int], np.ndarray],
        slice_: slice = slice(-1, None),
    ):
        self.operation = operation
        super().__init__(name, vocab, slice_=slice_)

    def __call__(self, window: int = 2) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'rolling')


class RollingReduction(Rolling):
    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'rolling_reduction')


class GroupOperator(Word):
    def __init__(
        self,
        name: str,
        vocab: Vocabulary,
        operation: GroupOperation,
        slice_: slice = slice(-1, None),
        ascending: bool = True,
        allow_group_drops: bool = True,
    ):
        self.ascending = ascending
        self.operation = operation
        self.allow_group_drops = allow_group_drops
        super().__init__(name, vocab, slice_)

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'group')


class Ntile(GroupOperator):
    def __init__(self, name: str, vocab: Vocabulary):
        from ._kernels import Kernel

        super().__init__(
            name,
            vocab,
            operation=Kernel('ntile'),
            slice_=slice(None),
            allow_group_drops=False,
        )

    def __call__(self, bucket_count: int = 2) -> Word:
        if not isinstance(bucket_count, int) or bucket_count < 1:
            raise ValueError('bucket_count must be a positive integer')
        from ._kernels import Kernel

        self.operation = Kernel('ntile', argument=float(bucket_count))
        return super().__call__(locals())


@dataclass(kw_only=True, eq=False)
class GroupOperatorColumn(Column):
    operation: GroupOperation
    ascending: bool = True

    def operate(self) -> None:
        _operate_column(self, 'kernel')


class Roll(Word):
    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'roll')


class Drop(Word):
    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'drop')


class Reverse(Word):
    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'reverse')


class Interleave(Word):
    def __call__(self, parts: int = 2) -> Word:
        self.parts = parts
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'interleave')


class HSort(Word):
    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'hsort')


class HeaderSet(Word):
    def __call__(self, *headers: str) -> Word:
        self.headers = headers[0].split(',') if len(headers) == 1 else headers
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'hset')


class HeaderSetAll(Word):
    def __call__(self, *headers: str) -> Word:
        self.headers = headers[0].split(',') if len(headers) == 1 else headers
        return super().__call__()

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'hsetall')


class HeaderFormat(Word):
    format_spec: str

    def __call__(self, format_spec: str) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'hformat')


class HeaderReplace(Word):
    old: str | re.Pattern
    new: str
    regex: bool
    flags: int

    def __call__(
        self, old: str | re.Pattern, new: str = '', regex: bool = False, flags: int = 0
    ) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'hreplace')


class HeaderApply(Word):
    header_func: Callable[[str], str]

    def __call__(self, header_func: Callable[[str], str]) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'happly')


class HeaderIndex(Word):
    start: int | None
    stop: int | None

    def __call__(self, start: int | None, stop: int | None) -> Word:
        return super().__call__(locals())

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'hindex')


class HeaderAlphabetize(Word):
    @staticmethod
    def alphabet_generator():
        n = 0
        while True:
            yield _native.alphabet_label(n)
            n += 1

    def operate(self, stack: list[Column]) -> None:
        _operate_word(self, stack, 'halpha')
