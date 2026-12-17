from __future__ import annotations

import logging
import re
import sys
from typing import Any, Callable

import numpy as np

from ._kernels import REDUCTION, ROLLING, SCAN, GroupOperation, Kernel
from .base import ResampleMethod, Word
from .words import (
    Call,
    Cleave,
    Coalesce,
    Compose,
    Constant,
    ConstantRange,
    Daycount,
    DivideByLast,
    FFill,
    Fill,
    FillFirst,
    FromPandas,
    GroupOperator,
    HeaderAlphabetize,
    HeaderApply,
    HeaderFormat,
    HeaderIndex,
    HeaderReplace,
    HeaderSet,
    HeaderSetAll,
    HMap,
    HSort,
    IfExists,
    IfExistsElse,
    IfHeaders,
    IfHeadersElse,
    Interleave,
    Join,
    Map,
    Ntile,
    Partial,
    PeriodOrdinal,
    Quotation,
    RandomNormal,
    Reduction,
    Repeat,
    Resample,
    Reverse,
    Roll,
    Rolling,
    RollingReduction,
    Saved,
    SetPeriodicity,
    SetStart,
    SubtractLast,
    Timestamp,
    YearFraction,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)


def expanding_wrapper(
    func: Callable[..., Any],
) -> GroupOperation:
    if type(func) is Kernel:
        return func

    def wrapper(
        a: np.ndarray, out: np.ndarray, func: Callable[..., Any] = func
    ) -> None:
        mask = np.all(~np.isnan(a), axis=1)
        if not np.all(~mask):
            out[mask] = func(a[mask])
        out[~mask] = np.nan

    return wrapper


type Entry = tuple[str, str, Callable[..., Word]]


class Vocabulary(dict[str, Entry]):
    def resolve(self, name: str) -> Word | None:
        if re.match(r'c\d[_\d]*', name) is not None:
            return Constant('c', self)(float(name[1:].replace('_', '.')))
        elif re.match(r'c_\d[_\d]*', name) is not None:
            return Constant('c', self)(-float(name[2:].replace('_', '.')))
        elif re.match(r'r\d+', name) is not None:
            return Constant('c', self)(*range(int(name[1:])))
        elif name in self:
            entry = self[name]
            word = entry[-1](name, self)
            word.__doc__ = entry[1]
            return word
        else:
            return None

    def __getattr__(self, name: str) -> Any:
        if name == 'resolve':
            return self.__getattribute__('resolve')
        word = self.resolve(name)
        if word is not None:
            return word
        else:
            return self.__getattribute__(name)


vocab: Vocabulary = Vocabulary()


cat = 'Column Creation'
vocab['c'] = (cat, 'Pushes constant columns for each of _values_', Constant)
vocab['r'] = (
    cat,
    'Pushes constant columns for each whole number from 0 to _n_ - 1',
    ConstantRange,
)
vocab['nan'] = (
    cat,
    'Pushes a constant nan-valued column',
    lambda name, vocab: Constant(name, vocab)(np.nan),
)
vocab['randn'] = (
    cat,
    'Pushes a column with values from a random normal distribution',
    RandomNormal,
)
vocab['timestamp'] = (
    cat,
    'Pushes a column with the timestamp of the end of the period',
    Timestamp,
)
vocab['period_ordinal'] = (
    cat,
    'Pushes a column with the period ordinal',
    PeriodOrdinal,
)
vocab['day_count'] = (
    cat,
    'Pushes a column with the number of days in the period',
    Daycount,
)
vocab['year_frac'] = (
    cat,
    'Pushes a column with the actual/actual year fraction of the period',
    YearFraction,
)
vocab['load'] = (cat, 'Pushes columns saved to internal DB as _key_', Saved)
vocab['from_pandas'] = (
    cat,
    'Pushes columns from Pandas DataFrame or Series _pandas_',
    FromPandas,
)

cat = 'Stack Manipulation'
vocab['id'] = (cat, 'Identity/no-op', lambda name, vocab: Word(name, vocab))
vocab['pull'] = (
    cat,
    'Brings selected columns to the top',
    lambda name, vocab: Word(name, vocab, raise_on_empty=True),
)
vocab['dup'] = (
    cat,
    'Duplicates columns',
    lambda name, vocab: Word(
        name, vocab, slice_=slice(-1, None), copy_selected=True, raise_on_empty=True
    ),
)
vocab['keep'] = (
    cat,
    'Removes non-selected columns',
    lambda name, vocab: Word(name, vocab, discard_excluded=True),
)
vocab['drop'] = (
    cat,
    'Removes selected columns',
    lambda name, vocab: Word(
        name,
        vocab,
        inverse_selection=True,
        discard_excluded=True,
        copy_selected=False,
        slice_=slice(-1, None),
    ),
)
vocab['nip'] = (
    cat,
    'Removes non-selected columns, defaulting selection to top',
    lambda name, vocab: Word(
        name, vocab, discard_excluded=True, slice_=slice(-1, None)
    ),
)
vocab['roll'] = (cat, 'Permutes selected columns', Roll)
vocab['swap'] = (
    cat,
    'Swaps top and bottom selected columns',
    lambda name, vocab: Roll(name, vocab, slice(-2, None)),
)
vocab['rev'] = (cat, 'Reverses the order of selected columns', Reverse)
vocab['interleave'] = (
    cat,
    'Divides columns in _parts_ groups and interleaves the groups',
    Interleave,
)
vocab['hsort'] = (cat, 'Sorts columns by header', HSort)

vocab['q'] = (
    'Quotation',
    'Wraps the following words until *p* as a quotation, or '
    + 'wraps _quoted_ expression as a quotation',
    Quotation,
)

cat = 'Header manipulation'
vocab['hset'] = (cat, 'Set headers to _*headers_ ', HeaderSet)
vocab['hsetall'] = (
    cat,
    'Set headers to _*headers_ repeating, if necessary',
    HeaderSetAll,
)
vocab['hformat'] = (cat, 'Apply _format_spec_ to headers', HeaderFormat)
vocab['hreplace'] = (
    cat,
    'Replace _old_ with _new_ in headers; set _regex=True_ for regex replacement',
    HeaderReplace,
)
vocab['happly'] = (cat, 'Apply _header_func_ to headers_', HeaderApply)
vocab['hindex'] = (cat, 'Slice headers from _start_ to _stop_', HeaderIndex)
vocab['halpha'] = (cat, 'Set headers to alphabetical values', HeaderAlphabetize)

cat = 'Combinators'
vocab['call'] = (cat, 'Applies quotation', Call)
vocab['call0'] = (
    cat,
    'Shortcut for applying quotation without consuming anything from stack',
    lambda name, vocab: Call(name, vocab).cols[-1:0],
)
vocab['map'] = (cat, 'Applies quotation in groups of _every_', Map)
vocab['repeat'] = (cat, 'Applies quotation _times_ times', Repeat)
vocab['hmap'] = (
    cat,
    'Applies quotation to stacks created grouping columns by header',
    HMap,
)
vocab['cleave'] = (cat, 'Applies all preceding quotations', Cleave)
vocab['ifexists'] = (
    cat,
    'Applies quotation if stack has at least _count_ columns',
    IfExists,
)
vocab['ifexistselse'] = (
    cat,
    'Applies top quotation if stack has at least _count_ columns'
    + ', otherwise applies second quotation',
    IfExistsElse,
)
vocab['ifheaders'] = (
    cat,
    'Applies top quotation if list of column headers fulfills _predicate_',
    IfHeaders,
)
vocab['ifheaderselse'] = (
    cat,
    'Applies quotation if list of column headers fulfills _predicate_'
    + ', otherwise applies second quotation',
    IfHeadersElse,
)
vocab['partial'] = (cat, 'Pushes stack columns to the front of quotation', Partial)
vocab['compose'] = (cat, 'Combines quotations', Compose)

cat = 'Data cleanup'
vocab['fill'] = (cat, 'Fills nans with _value_ ', Fill)
vocab['ffill'] = (
    cat,
    'Fills nans with previous values, looking back _lookback_ before range '
    + 'and leaving trailing nans unless not _leave_end_',
    FFill,
)
vocab['fillfirst'] = (
    cat,
    'Fills first row with previous non-nan value, looking back _lookback_ '
    + ' before range',
    FillFirst,
)
vocab['sync'] = (
    cat,
    'Align available data by setting all values to NaN when any values is NaN',
    lambda name, vocab: GroupOperator(
        name, vocab, Kernel('sync', SCAN), slice_=slice(None)
    ),
)
vocab['join'] = (cat, 'Joins two columns at _date_', Join)
vocab['zero_first'] = (
    cat,
    'Changes first value to zero',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('zero_first')),
)
vocab['zero_to_na'] = (
    cat,
    'Changes zeros to nans',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('zero_to_na')),
)
cat = 'Resample methods'
vocab['resample_sum'] = (
    cat,
    'Sets periodicity resampling method to sum',
    lambda name, vocab: Resample(name, vocab, ResampleMethod.SUM),
)
vocab['resample_last'] = (
    cat,
    'Sets periodicity resampling method to last',
    lambda name, vocab: Resample(name, vocab, ResampleMethod.LAST),
)
vocab['resample_avg'] = (
    cat,
    'Sets periodicity resampling method to avg',
    lambda name, vocab: Resample(name, vocab, ResampleMethod.AVG),
)
vocab['resample_lastnofill'] = (
    cat,
    'Sets periodicity resampling method to last with no fill',
    lambda name, vocab: Resample(name, vocab, ResampleMethod.LAST_NOFILL),
)
vocab['resample_first'] = (
    cat,
    'Sets periodicity resampling method to first',
    lambda name, vocab: Resample(name, vocab, ResampleMethod.FIRST),
)
vocab['resample_firstnofill'] = (
    cat,
    'Sets periodicity resampling method to first',
    lambda name, vocab: Resample(name, vocab, ResampleMethod.FIRST_NOFILL),
)
vocab['resample_min'] = (
    cat,
    'Sets periodicity resampling method to min',
    lambda name, vocab: Resample(name, vocab, ResampleMethod.MIN),
)
vocab['resample_max'] = (
    cat,
    'Sets periodicity resampling method to max',
    lambda name, vocab: Resample(name, vocab, ResampleMethod.MAX),
)
vocab['set_periodicity'] = (
    cat,
    'Changes column periodicity to _periodicity_, then resamples',
    SetPeriodicity,
)
vocab['set_start'] = (cat, 'Changes period start to _start_, then resamples', SetStart)


_funcs = [
    (
        'add',
        'Addition',
        Kernel('add', REDUCTION),
        Kernel('add', ROLLING),
        Kernel('add', SCAN),
    ),
    ('sub', 'Subtraction', Kernel('sub', REDUCTION), None, Kernel('sub', SCAN)),
    ('mul', 'Multiplication', Kernel('mul', REDUCTION), None, Kernel('mul', SCAN)),
    ('div', 'Division', Kernel('div', REDUCTION), None, None),
    ('pow', 'Power', Kernel('pow', REDUCTION), None, None),
    ('mod', 'Modulo', Kernel('mod', REDUCTION), None, None),
    (
        'avg',
        'Arithmetic average',
        Kernel('avg', REDUCTION),
        Kernel('avg', ROLLING),
        Kernel('avg', SCAN),
    ),
    (
        'std',
        'Standard deviation',
        Kernel('std', REDUCTION),
        Kernel('std', ROLLING),
        Kernel('std', SCAN),
    ),
    (
        'var',
        'Variance',
        Kernel('var', REDUCTION),
        Kernel('var', ROLLING),
        Kernel('var', SCAN),
    ),
    (
        'min',
        'Minimum',
        Kernel('min', REDUCTION),
        Kernel('min', ROLLING),
        Kernel('min', SCAN),
    ),
    (
        'max',
        'Maximum',
        Kernel('max', REDUCTION),
        Kernel('max', ROLLING),
        Kernel('max', SCAN),
    ),
    ('med', 'Median', Kernel('med', REDUCTION), Kernel('med', ROLLING), None),
    ('lag', 'Lag', None, Kernel('lag', ROLLING), Kernel('lag', SCAN)),
    ('dif', 'Lagged difference', None, Kernel('dif', ROLLING), Kernel('dif', SCAN)),
    ('ret', 'Lagged return', None, Kernel('ret', ROLLING), Kernel('ret', SCAN)),
    (
        'ewm',
        'Exponentially-weighted moving average',
        None,
        Kernel('ewm', ROLLING),
        None,
    ),
    ('ewv', 'Exponentially-weighted variance', None, Kernel('ewv', ROLLING), None),
    (
        'ews',
        'Exponentially-weighted standard deviation',
        None,
        Kernel('ews', ROLLING),
        None,
    ),
    ('zsc', 'Z-score', None, Kernel('zsc', ROLLING), None),
]
for code, desc, red, roll, scan in _funcs:
    if red:
        vocab[code] = (
            'Row-wise Reduction',
            desc,
            lambda name, vocab, func=red: Reduction(name, vocab, func),
        )
        vocab[f'n{code}'] = (
            'Row-wise Reduction Ignoring NaNs',
            desc,
            lambda name, vocab, func=red: Reduction(name, vocab, func)(True),
        )
    if roll:
        vocab[f'r{code}'] = (
            'Rolling Window',
            desc,
            lambda name, vocab, func=roll: Rolling(name, vocab, func),
        )
    if scan:
        vocab[f'c{code}'] = (
            'Cumulative',
            desc,
            lambda name, vocab, func=scan: GroupOperator(
                name, vocab, expanding_wrapper(func)
            ),
        )
        vocab[f'rc{code}'] = (
            'Reverse Cumulative',
            desc,
            lambda name, vocab, func=scan: GroupOperator(
                name, vocab, expanding_wrapper(func), ascending=False
            ),
        )


def _comparison(
    operation: Callable[..., np.ndarray],
) -> Callable[[np.ndarray], np.ndarray]:
    if type(operation) is Kernel:
        return operation

    def compare(inputs: np.ndarray) -> np.ndarray:
        return operation(inputs[:, 0], inputs[:, 1]).astype(float)

    return compare


_comparisons = [
    ('greater', 'Greater than', Kernel('greater', REDUCTION)),
    ('greater_equal', 'Greater than or equal to', Kernel('greater_equal', REDUCTION)),
    ('less', 'Less than', Kernel('less', REDUCTION)),
    ('less_equal', 'Less than or equal to', Kernel('less_equal', REDUCTION)),
    ('not_equal', 'Not equal to', Kernel('not_equal', REDUCTION)),
    ('equal', 'Equal to', Kernel('equal', REDUCTION)),
]
for code, desc, operation in _comparisons:
    vocab[code] = (
        'Row-wise Comparison',
        desc,
        lambda name, vocab, operation=operation: Reduction(
            name, vocab, _comparison(operation)
        ),
    )


vocab['coalesce'] = (
    'Row-wise Reduction',
    'Returns the first non-nan value across selected columns for each row',
    Coalesce,
)


vocab['rcov'] = (
    'Rolling Window',
    'Covariance',
    lambda name, vocab: RollingReduction(
        name, vocab, Kernel('cov', ROLLING), slice_=slice(-2, None)
    ),
)
vocab['rcor'] = (
    'Rolling Window',
    'Correlation',
    lambda name, vocab: RollingReduction(
        name, vocab, Kernel('cor', ROLLING), slice_=slice(-2, None)
    ),
)
vocab['ewm_mean'] = vocab.pop('rewm')
vocab['ewm_var'] = vocab.pop('rewv')
vocab['ewm_std'] = vocab.pop('rews')


cat = 'One-for-one functions'
vocab['neg'] = (
    cat,
    'Additive inverse',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('neg')),
)
vocab['inv'] = (
    cat,
    'Multiplicative inverse',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('inv')),
)
vocab['abs'] = (
    cat,
    'Absolute value',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('abs')),
)
vocab['sqrt'] = (
    cat,
    'Square root',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('sqrt')),
)
vocab['log'] = (
    cat,
    'Natural log',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('log')),
)
vocab['exp'] = (
    cat,
    'Exponential',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('exp')),
)
vocab['lnot'] = (
    cat,
    'Logical not',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('lnot')),
)
vocab['expm1'] = (
    cat,
    'Exponential minus one',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('expm1')),
)
vocab['log1p'] = (
    cat,
    'Natural log of increment',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('log1p')),
)
vocab['sign'] = (
    cat,
    'Sign',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('sign')),
)
vocab['rank'] = (
    cat,
    'Row-wise rank',
    lambda name, vocab: GroupOperator(
        name, vocab, Kernel('rank'), slice_=slice(None), allow_group_drops=False
    ),
)
vocab['ntile'] = (
    cat,
    'Row-wise buckets',
    Ntile,
)
vocab['percentile'] = (
    cat,
    'Row-wise percentile rank',
    lambda name, vocab: GroupOperator(
        name, vocab, Kernel('percentile'), slice_=slice(None), allow_group_drops=False
    ),
)
vocab['div_last'] = (
    cat,
    'Divides all columns by the final column',
    DivideByLast,
)
vocab['sub_last'] = (
    cat,
    'Subtracts the final column from all preceding columns',
    SubtractLast,
)
vocab['inc'] = (
    cat,
    'Increment',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('inc')),
)
vocab['dec'] = (
    cat,
    'Decrement',
    lambda name, vocab: GroupOperator(name, vocab, Kernel('dec')),
)
