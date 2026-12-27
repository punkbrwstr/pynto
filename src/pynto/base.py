from __future__ import annotations

import copy
import datetime
import logging
import sys
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .vocabulary import Vocabulary

import numpy as np

from . import database as db
from .periods import Periodicity, Range

type Bounds = tuple[datetime.date, datetime.date, Periodicity]

DEBUG = False

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)


def toggle_debug():
    global DEBUG
    DEBUG = not DEBUG
    if DEBUG:
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.INFO)


def debug_col_repr(c: Column, n: int) -> str:
    return (
        f'{" " * n}c{c.id_}/s{str(id(c.shared))[-4:]}'
        + f' g{str(id(c.group))[-4:]}({",".join([f"s{str(id(s))[-4:]}" for s in c.group.members])})'
        + f'-{c.name} "{c.header}" [{c.range_}]'
    )


def debug_stack(stack: list[Column], title: str = '', offset: int = 4) -> str:
    if stack:
        repr_ = (' ' * offset) + title
        offset += 4
        for c in stack:
            repr_ += debug_col_repr(c, offset) + '\n'
            repr_ += debug_stack(c.shared.open_inputs, 'open inputs', offset + 4)
            key = c.range_
            repr_ += debug_stack(
                (c.group.closed_inputs.get(key) if key is not None else None) or [],
                'group inputs',
                offset + 4,
            )
        return repr_ + '\n'
    else:
        return ''


class ColumnIDGenerator:
    def __init__(self):
        self.current = 0

    def get_next(self):
        self.current += 1
        return self.current

    def reset(self):
        self.current = 0


_IDs = ColumnIDGenerator()
_range_requests: ContextVar[list[tuple[Column, Range]] | None] = ContextVar(
    'pynto_range_requests', default=None
)
_bounds_requests: ContextVar[dict[Shared, Bounds | None] | None] = ContextVar(
    'pynto_bounds_requests', default=None
)
_compute_requests: ContextVar[Column | None] = ContextVar(
    'pynto_compute_requests', default=None
)


class ResampleMethod(Enum):
    LAST = 1
    SUM = 2
    AVG = 3
    LAST_NOFILL = 4
    MIN = 5
    MAX = 6
    FIRST = 7
    FIRST_NOFILL = 8


@dataclass(eq=False)
class Shared:
    ordinal: int = 0
    open_inputs: list[Column] = field(default_factory=list)
    columns: set[Column] = field(default_factory=set)


@dataclass
class GroupShared:
    allow_drops: bool = True
    members: dict[Shared, None] = field(default_factory=dict)
    outputs: dict[tuple[Range, ResampleMethod], None | np.ndarray] = field(
        default_factory=dict
    )
    closed_inputs: dict[Range, list[Column]] = field(default_factory=dict)


@dataclass(eq=False)
class Column:
    header: str = ''
    range_: Range | None = None
    shared: Shared = field(default_factory=Shared)
    group: GroupShared = field(default_factory=GroupShared)
    resampler: ResampleMethod = ResampleMethod.LAST
    id_: int = field(default_factory=_IDs.get_next)
    name: str | None = None
    _is_copy: bool = False
    _computed_key: tuple[int, ResampleMethod] | None = None
    _inputs_key: int | None = None
    _inputs_cache: list[Column] | None = None

    def __post_init__(self):
        self.shared.columns.add(self)
        if not self._is_copy:
            self.group.members[self.shared] = None
            if not self.name:
                self.name = self.__class__.__name__

    def operate(self) -> None:
        pass

    def get_bounds(self) -> tuple[datetime.date, datetime.date, Periodicity] | None:
        requested = _bounds_requests.get()
        if requested is not None and self.shared in requested:
            return requested[self.shared]
        bounds = None
        for col in reversed(self.shared.open_inputs):
            upstream = col.get_bounds()
            if upstream is not None:
                if bounds is None:
                    bounds = upstream
                else:
                    bounds = (
                        min(bounds[0], upstream[0]),
                        max(bounds[1], upstream[1]),
                        upstream[2],
                    )
        return bounds

    def compute(self) -> None:
        assert self.range_ is not None
        if _compute_requests.get() is not self:
            self.group.outputs[(self.range_, self.resampler)] = np.empty(
                (len(self.range_), len(self.group.members)), order='F'
            )
        self._computed_key = (id(self.range_), self.resampler)
        self.operate()
        if self.range_ in self.group.closed_inputs:
            del self.group.closed_inputs[self.range_]

    @property
    def inputs(self) -> list[Column]:
        if self.range_ is None:
            return self.shared.open_inputs
        key = id(self.range_)
        if self._inputs_key == key and self._inputs_cache is not None:
            return self._inputs_cache
        inputs = self.group.closed_inputs.get(self.range_) or self.shared.open_inputs
        self._inputs_key = key
        self._inputs_cache = inputs
        return inputs

    @property
    def computed(self) -> bool:
        if self.range_ is None:
            return False
        key = (id(self.range_), self.resampler)
        if self._computed_key == key:
            return True
        if (self.range_, self.resampler) in self.group.outputs:
            self._computed_key = key
            return True
        return False

    @property
    def group_values(self) -> np.ndarray:
        assert self.range_ is not None
        result = self.group.outputs[(self.range_, self.resampler)]
        assert result is not None
        return result

    @property
    def values(self) -> np.ndarray:
        c = self.shared.ordinal
        return self.group_values[:, c : c + 1]

    def set_range(self, range_: Range) -> None:
        self.range_ = range_
        requests = _range_requests.get()
        if requests is not None:
            requests.append((self, range_))
            return
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f'   c{self.id_} -> {range_}')
        if range_ not in self.group.closed_inputs:
            inputs = []
            for i, shared in enumerate(self.group.members.keys()):
                inputs.extend([copy.copy(in_) for in_ in shared.open_inputs])
                for col in shared.columns:
                    col.shared.ordinal = i
            self.set_input_range(inputs)
            self.group.closed_inputs[(range_)] = inputs

    def set_input_range(self, inputs: list[Column]) -> None:
        assert self.range_ is not None
        for col in inputs:
            col.set_range(self.range_)

    @property
    def input_values(self) -> np.ndarray:
        assert self.range_ is not None, 'Cannot get input values before range set.'
        inputs = self.group.closed_inputs[self.range_]
        assert len(inputs) > 0, 'Empty inputs.'
        assert len(set([c.range_ for c in inputs])) == 1, (
            'All input ranges must be the same to use input_values funtion'
        )
        assert inputs[0].range_ is not None
        return np.concatenate([c.values for c in inputs]).reshape(
            (len(inputs[0].range_), len(inputs)), order='F'
        )

    def drop(self):
        self.shared.columns.remove(self)
        if self.group.allow_drops and len(self.shared.columns) == 0:
            del self.group.members[self.shared]

    def __copy__(self):
        id_ = _IDs.get_next()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f'*Copying c{self.id_} -> c{id_}')
        return replace(self, id_=id_, _is_copy=True)

    def __hash__(self):
        return hash(self.id_)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Column):
            return NotImplemented
        return self.id_ == other.id_

    def __del__(self):
        pass  # logger.debug('destroying '+ debug_col_repr(self, 4))


@dataclass(kw_only=True, eq=False)
class SavedColumn(Column):
    md: db.Metadata

    def get_bounds(self) -> tuple[datetime.date, datetime.date, Periodicity] | None:
        return (self.md[0][-1], self.md.expand()[-1][-1], self.md.periodicity)


class _ColsAccessor:
    def __init__(self, word: Word):
        self._word = word

    def __getitem__(self, key: int | slice | str | list[str] | tuple[str, ...]) -> Word:
        if isinstance(key, int):
            if key == -1:
                self._word.slice_ = slice(key, None)
            else:
                self._word.slice_ = slice(key, key + 1)
        elif isinstance(key, slice):
            self._word.slice_ = key
        elif isinstance(key, str):
            self._word.filters = [key]
        elif isinstance(key, list | tuple):
            self._word.filters = list(key)
        else:
            raise IndexError('Invalid column indexer')
        return self._word


class Word:
    def __init__(
        self,
        name: str,
        vocab: Vocabulary,
        slice_: slice = slice(None),
        copy_selected: bool = False,
        discard_excluded: bool = False,
        inverse_selection: bool = False,
        raise_on_empty: bool = False,
    ):
        self.name = name
        self.vocab = vocab
        self.slice_ = slice_
        self.copy_selected = copy_selected
        self.discard_excluded = discard_excluded
        self.inverse_selection = inverse_selection
        self.raise_on_empty = raise_on_empty
        self.filters: list[str] | None = None
        self.next_: Word | None = None
        self.prev: Word | None = None
        self.called: bool = False

    def operate(self, stack: list[Column]) -> None:
        if self.raise_on_empty and len(stack) == 0:
            raise IndexError(f'Empty stack for {self.name}')
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> Word:
        self.called = True
        locals_dict = args[0] if args else None
        if locals_dict:
            for key, value in locals_dict.items():
                if key not in ['__class__', 'self']:
                    setattr(self, key, value)
        return self

    def __add__(self, addend: Word | int | float, copy_addend: bool = True) -> Word:
        if isinstance(addend, (int, float)):
            from .words import Constant

            addend = Constant('c', self.vocab)(addend)
        this = self.copy_expression()
        if copy_addend:
            addend_tail = addend.copy_expression()
        else:
            addend_tail = addend
        addend_head = addend_tail._head()
        if this is not None:
            this.next_ = addend_head
            addend_head.prev = this
        return addend_tail

    def __radd__(self, addend: int | float) -> Word:
        if isinstance(addend, (int, float)):
            from .words import Constant

            const = Constant('c', self.vocab)(addend)
            return const.__add__(self)
        return NotImplemented

    def __invert__(self) -> Word:
        if (
            isinstance(self, Quotation)
            and hasattr(self, 'quoted')
            and self.prev is None
        ):
            assert self.quoted is not None
            return self.quoted.copy_expression()
        q = Quotation('q', self.vocab)
        q.quoted = self.copy_expression()
        return q

    @property
    def cols(self) -> _ColsAccessor:
        return _ColsAccessor(self)

    @property
    def copy(self) -> Word:
        self.copy_selected = True
        return self

    @property
    def discard(self) -> Word:
        self.discard_excluded = True
        return self

    def build_stack(self, stack: list[Column] | None = None) -> list[Column]:
        from ._engine import build_stack

        return build_stack(self, stack)

    @property
    def stack(self) -> list[Column]:
        return self.build_stack()

    @property
    def columns(self) -> list[str]:
        return [col.header for col in self.stack]

    @property
    def last(self) -> Any:
        return Evaluator(self)[-1:].iloc[-1]

    @property
    def all(self) -> Any:
        return Evaluator(self)[:]

    @property
    def rows(self) -> Evaluator:
        return Evaluator(self)

    @property
    def values(self) -> Evaluator:
        return Evaluator(self, True)

    def __copy__(self) -> Word:
        cls = self.__class__
        copied = cls.__new__(cls)
        copied.__dict__.update(self.__dict__)
        return copied

    def copy_expression(self) -> Word:
        first = copy.copy(self)
        current = first
        while current.prev is not None:
            prev = copy.copy(current.prev)
            current.prev = prev
            prev.next_ = current
            current = prev
        return first

    def _head(self) -> Word:
        current = self
        while current.prev is not None:
            current = current.prev
        return current

    def _tail(self) -> Word:
        current = self
        while current.next_ is not None:
            current = current.next_
        return current

    @property
    def local(self) -> Word:
        call_word = self.vocab.resolve('call')
        assert call_word is not None
        call_word.slice_ = slice(-1, 0)
        return (~self) + call_word

    def __str__(self) -> str:
        ignore = (
            'prev next_ closed called generator slice_ filters copy_selected'
            + ' discard_excluded inverse_selection operation __doc__'
            + ' name allow_group_drops ascending raise_on_empty vocab'
        )
        str_args = []
        for k, v in self.__dict__.items():
            if k != self and k not in ignore.split():
                if isinstance(v, str):
                    str_args.append(f"{k}='{v[:2000]}'")
                    if len(v) > 2000:
                        str_args[-1] += '...'
                else:
                    str_args.append(f'{k}={str(v)}')
        s = self.name
        if str_args:
            s += f'({", ".join(str_args)})'
        if self.filters:
            s += f'.cols[{self.filters}]'
        else:
            s += f'.cols[{self.slice_.start or ""}:{self.slice_.stop or ""}:{self.slice_.step or ""}]'
        return s

    def __repr__(self) -> str:
        s = ''
        current = self
        while True:
            s = current.__str__() + s
            if current.prev is None:
                break
            else:
                s = '\n    + ' + s
                current = current.prev
        s = 'pt.' + s
        return s


class Quotation(Word):
    def __init__(self, name: str, vocab: Vocabulary, slice_: slice = slice(-1, 0)):
        self.quoted: Word | None = None
        super().__init__(name, vocab, slice_)


def resample(
    to_range: Range,
    to_values: np.ndarray,
    from_range: Range,
    from_values: np.ndarray,
    method: ResampleMethod,
) -> None:
    if (
        method is ResampleMethod.LAST
        and to_range.periodicity.annualization_factor
        > from_range.periodicity.annualization_factor
    ):
        if not from_range or not to_range:
            return
        # The next source period bounds the final observation's carry-forward.
        source_dates = np.fromiter(
            (period[-1].toordinal() for period in from_range.expand()),
            dtype=np.int64,
            count=len(from_range) + 1,
        )
        target_dates = np.fromiter(
            (period[-1].toordinal() for period in to_range),
            dtype=np.int64,
            count=len(to_range),
        )
        positions = np.searchsorted(source_dates, target_dates, side='right') - 1
        valid = (positions >= 0) & (positions < len(from_values))
        to_values[valid] = from_values[positions[valid]]
        return
    idx, idx_input = from_range.resample_indicies(to_range, False)
    match method:
        case ResampleMethod.LAST:
            x = from_values.ravel()
            where = np.where(~np.isnan(x), np.arange(len(x)), 0)
            np.maximum.accumulate(where, out=where)
            from_values[:] = x[where][:, None]
            to_values[idx] = from_values[idx_input]
        case ResampleMethod.LAST_NOFILL:
            to_values[idx] = from_values[idx_input]
        case ResampleMethod.FIRST_NOFILL:
            idx_input = [0] + [x + 1 for x in idx_input[:-1]]
            to_values[idx] = from_values[idx_input]
        case ResampleMethod.FIRST:
            x = from_values.ravel()[::-1]
            where = np.where(~np.isnan(x), np.arange(len(x)), 0)
            np.maximum.accumulate(where, out=where)
            from_values[:] = x[where][::-1][:, None]
            idx_input = [0] + [x + 1 for x in idx_input[:-1]]
            to_values[idx] = from_values[idx_input]
        case ResampleMethod.SUM:
            sums = np.nancumsum(from_values)
            to_values[idx[0]] = sums[idx_input[0]]
            to_values[idx[1:]] = (sums[idx_input[1:]] - sums[idx_input[:-1]])[:, None]
        case ResampleMethod.AVG:
            sums = np.nancumsum(from_values)
            counts = np.nancumsum(from_values / from_values)
            to_values[idx[0]] = sums[idx_input[0]]
            to_values[idx[1:]] = (sums[idx_input[1:]] - sums[idx_input[:-1]])[:, None]
            to_values[idx[1:]] /= (counts[idx_input[1:]] - counts[idx_input[:-1]])[
                :, None
            ]
        case ResampleMethod.MIN:
            x = from_values.ravel()[::-1]
            where = np.where(~np.isnan(x), np.arange(len(x)), 0)
            np.maximum.accumulate(where, out=where)
            idx_input = [0] + [x + 1 for x in idx_input[:-1]]
            to_values[idx] = np.minimum.reduceat(x[where][::-1], idx_input)[:, None]
        case ResampleMethod.MAX:
            x = from_values.ravel()[::-1]
            where = np.where(~np.isnan(x), np.arange(len(x)), 0)
            np.maximum.accumulate(where, out=where)
            idx_input = [0] + [x + 1 for x in idx_input[:-1]]
            to_values[idx] = np.maximum.reduceat(x[where][::-1], idx_input)[:, None]


class Evaluator:
    def __init__(self, word: Word, values_only: bool = False):
        self.word = word
        self.values_only = values_only
        self.stats: dict[str, int | float] = {}
        self._stack: list[Column] | None = None

    def compile(self) -> Evaluator:
        """Build the column stack once for sequential queries against stable metadata.

        Each query reads values again. Recompile after changing the expression,
        database, source columns or their date bounds, or replacing a frame.
        """
        compiled = Evaluator(self.word, self.values_only)
        compiled._stack = self.word.build_stack()
        return compiled

    def __getitem__(self, key: slice | int | str | Range) -> Any:
        from ._engine import evaluate

        return evaluate(self, key)
