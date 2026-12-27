![pynto logo](https://raw.githubusercontent.com/punkbrwstr/pynto/main/resources/pynto.png)

# pynto — Composable time series analysis in Python

Define a calculation once and evaluate it over any date range. pynto automatically
loads the history needed for rolling windows, lags and other dependencies.

pynto uses [concatenative programming](https://en.wikipedia.org/wiki/Concatenative_programming_language).
Each operation, called a _word_, is a function from a stack of columns to a new
stack. The `+` operator composes words from left to right, so `f + g` means
“apply `f`, then apply `g` to the resulting stack.” The whole expression is
itself a word you can reuse in larger calculations.

## Why pynto?

- **Expressive** — Compose small, reusable operations into complex calculations using Python and combinatory logic.
- **Lazy** — Define calculations once and evaluate them over any date range. pynto automatically includes the history needed for rolling averages, lags and other calculations.
- **Fast** — A native C engine optimizes computation graphs, reuses shared results and limits evaluation to the data needed.
- **Batteries included** — Store and incrementally update time series in the built-in database.
- **Interoperable** — Work directly with pandas DataFrames and NumPy arrays.

## Installation

Requires Python 3.12 or later. See [Building and validation](https://github.com/punkbrwstr/pynto/blob/main/CONTRIBUTING.md)
for source builds and tests.

```sh
pip install pynto
```

## Quick start

Save two price series to an in-memory SQLite database, then calculate each
price’s deviation from its three-day moving average.

```python
import pandas as pd
import pynto as pt

pt.use_sqlite(path=":memory:")
prices = pd.DataFrame(
    {"A": [10., 12., 14., 13., 18.], "B": [20., 19., 18., 20., 22.]},
    index=pd.bdate_range("2026-01-05", periods=5),
)
pt.db["prices"] = prices

# Duplicate a column, average the copy, then subtract it from the original.
deviation = pt.dup + pt.ravg(3) + pt.sub

# Apply the same calculation independently to each saved column.
expr = pt.load("prices") + ~deviation + pt.map
print(expr.rows["2026-01-07":"2026-01-09"])
```

```text
              A    B
2026-01-07  2.0 -1.0
2026-01-08  0.0  1.0
```

The first result for A is already valid on January 7. pynto reads January 5
and 6 to compute the average, giving `14 - (10 + 12 + 14) / 3 = 2`.
As with Python slices, the stop date is exclusive.

## How does it work?

Words consume their operands from the stack. For example, `pt.sub` takes the
top two columns and replaces them with their difference. This is _postfix_
notation, also known as Reverse Polish Notation.

The `~` operator turns `deviation` into a _quotation_, a block of code passed
to another word. Here, `pt.map` is a _combinator_ that runs the quotation
once per column. A _column indexer_ such as `.cols[:2]` lets you target
specific columns.

## Working with time series

Use the same expression to inspect a single day or evaluate the full history.
By default, the quick start uses business days, so the slice ending on
January 10 includes Friday, January 9.

```python
friday = expr.rows["2026-01-09":"2026-01-10"]
history = expr.all
```

## Built-in database

Save pandas DataFrames and Series to SQLite or Redis. Use a file path in
`pt.use_sqlite(path="prices.sqlite3")` for persistent storage, or connect to
Redis with `pt.use_redis(host="localhost", port=6379, db=0)`.

Each column can be loaded or updated independently. To reuse the quick start
calculation on just A, select it by name in the database key.

```python
a_only = pt.load("prices#A") + deviation
print(a_only.rows["2026-01-07":"2026-01-09"])
```

The database also supports three-dimensional frames with a two-level MultiIndex.
Eligible reads can borrow the underlying data buffer. See [storage details](https://github.com/punkbrwstr/pynto/blob/main/docs/storage.md)
for copy behavior, [metadata caching](https://github.com/punkbrwstr/pynto/blob/main/docs/storage.md#metadata-caching)
and [migration from AWS backends](https://github.com/punkbrwstr/pynto/blob/main/docs/storage.md#migration-from-aws-backends).

## Performance

The [native C engine](https://github.com/punkbrwstr/pynto/blob/main/docs/native-execution.md) plans the input ranges needed
for each calculation, shares identical source requests and reuses memory as
intermediate results become unnecessary. For repeated queries over different
dates, [compile the expression](https://github.com/punkbrwstr/pynto/blob/main/README.md#row-indexers) once to reuse its column stack.

These historical measurements compare the native calculation engine with
pynto’s earlier Python engine at `627d743`, before native storage was added.
Times are medians of five calls on Windows x64 with CPython 3.13.5.

| Workload | Result shape | Reference | Native | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Synthetic, in-memory | 3000 x 32 | 70.88 ms | 7.14 ms | 9.92x |
| Amova, replay | 252 x 10314 | 1.724 s | 0.769 s | 2.24x |
| Whole scoped macro forecast, replay | 1344 x 66 | 846.34 ms | 730.89 ms | 1.16x |

See [benchmarks](https://github.com/punkbrwstr/pynto/blob/main/docs/benchmarks.md) for reproduction commands, workload
details and separate storage results, including cases where reads slowed down.

## Reference

### Composing words
_Words_ are composed using the `+` operator. Each word resolves from the `pt` namespace.
```
>>> # Compose words that add a column of 10s to the stack, duplicate the column,
>>> # and then multiply the columns together
>>> ten_squared = pt.c(10) + pt.dup + pt.mul
```

### Constant literals
Add constant-value columns to the stack using `pt.c(`_value_`)`.  You can also add constants directly with `+` using numeric literals.  `pt.r(`_n_`)` adds whole number-value constant columns from 0 to _n - 1_.
```
>>> ten_squared = pt.c(10) + pt.dup + pt.mul    # using pt.c()
>>> ten_squared = 10 + pt.dup + pt.mul          # using numeric literal with +
```

### Row indexers
To evaluate your expression, you use a row indexer.  Specify rows by date range using the `.rows[`_start_`:`_stop (exclusive)_`:`_periodicity_`]` syntax. None slicing arguments default to the widest range available.  _int_ indices also work with the `.rows` indexer. `.first`, and `.last` are included for convenience.
```
>>> ten_squared.rows['2021-06-01':'2021-06-03':'B']                   # evaluate over a two business day date range
              c10
2021-06-01     100.0
2021-06-02     100.0
```

When a report evaluates the same expression over several ranges, call
`.rows.compile()` or `.values.compile()` once to reuse its column stack.

```python
rows = (pt.load('prices') + pt.rret.cols[:]).rows.compile()
early = rows['2026-01-06':'2026-01-08']
late = rows['2026-01-08':'2026-01-10']
```

Each query creates a new evaluation graph and reads data again. Compilation
captures column selection, source metadata and any custom stack-building work.
Keep the evaluator local to one sequential operation and recompile if source
columns, date bounds, database or expression change. Replacing a saved frame
also requires recompilation because it assigns new storage identifiers.

### Quotations and Combinators
Combinators are higher-order functions that allow pynto to do more complicated things like branching and looping.  Combinators operate on quotations, expressions that are pushed to the stack instead of operating on the stack.  Use the `~` operator to create a quotation from a word or expression.  The `map` combinator applies a quotation at the top of the stack over each column below in the stack.
```
>>> (pt.c(9) + pt.c(10) + ~(pt.dup + pt.mul) + pt.map).last
                 c         c
2021-06-02      81.0     100.0
```

`~` supports single words, expressions, and nesting:
```
>>> ~pt.neg                                        # quote a single word
>>> ~(pt.dup + pt.mul)                             # quote an expression
>>> ~(~(pt.c(100) + pt.sub) + pt.call) + pt.map   # nested quotation
>>> ~~quoted_expr                                  # unquote (convert quotation back to word)
```

### Headers
Each column has a string header.  `hset` sets the header to a new value.  Headers are useful for filtering or arranging columns.
```
>>> (pt.c(9) + pt.c(10) + ~(pt.dup + pt.mul) + pt.map + pt.hset('a','b')).last
                 a         b
2021-06-02      81.0     100.0
```

### Column indexers
Column indexers specify the columns on which a _word_ operates, overriding the _word's_ default.  Use `.cols[`_indexer_`]` to set the column indexer.  Positive _int_ indices start from the bottom (left) of the stack and negative indices start from the top.

By default `add` has a column indexer of [-2:]
```
>>> (pt.r5 + pt.add).last
              c    c    c    c
2021-06-02  0.0  1.0  2.0  7.0
```
Change the column indexer of `add` to [:] to sum all columns
```
>>> (pt.r5 + pt.add.cols[:]).last
               c
2025-06-02  10.0
```
You can also index columns by header, using regular expressions
```
>>> (pt.r3 + pt.hset('a,b,c') + pt.add.cols['(a|c)']).last
              b    a
2025-06-02  1.0  2.0
```

Use `.copy` to keep the original columns and `.discard` to remove non-selected columns:
```
>>> (pt.r5 + pt.pull.cols[2:4].copy).values[0]     # copy selected, keep originals
>>> (pt.r5 + pt.pull.cols[2:4].discard).values[0]   # move selected, discard rest
>>> (pt.r5 + pt.pull.copy).values[0]                # copy with default selector
```

### Defining words
_Words_ are composed using the `+` operator.
```
>>> squared = pt.dup + pt.mul
>>> ten_squared2 = pt.c(10) + squared    # same thing
```

_Words_ can also be defined globally in the pynto vocabulary.
```
>>> pt.define['squared'] = pt.dup + pt.mul
```

## pynto built-in vocabulary

### Column Creation

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| c | Pushes constant columns for each of _values_ |  | [-1:0] |
| day_count | Pushes a column with the number of days in the period |  | [-1:0] |
| from_pandas | Pushes columns from Pandas DataFrame or Series _pandas_ | pandas: pd.DataFrame \| pd.Series, round_: bool = False | [-1:0] |
| load | Pushes columns saved to internal DB as _key_ | key: str | [-1:0] |
| nan | Pushes a constant nan-valued column |  | [-1:0] |
| period_ordinal | Pushes a column with the period ordinal |  | [-1:0] |
| r | Pushes constant columns for each whole number from 0 to _n_ - 1 | n: int | [-1:0] |
| randn | Pushes a column with values from a random normal distribution |  | [-1:0] |
| timestamp | Pushes a column with the timestamp of the end of the period |  | [-1:0] |
| year_frac | Pushes a column with the actual/actual year fraction of the period |  | [-1:0] |

### Combinators

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| call | Applies quotation |  | [:] |
| call0 | Shortcut for applying quotation without consuming anything from stack |  | [-1:0] |
| cleave | Applies all preceding quotations | num_quotations: int = -1 | [:] |
| compose | Combines quotations | num_quotations: int = 2 | [:] |
| hmap | Applies quotation to stacks created grouping columns by header |  | [:] |
| ifexists | Applies quotation if stack has at least _count_ columns | count: int = 1 | [:] |
| ifexistselse | Applies top quotation if stack has at least _count_ columns, otherwise applies second quotation | count: int = 1 | [:] |
| ifheaders | Applies top quotation if list of column headers fulfills _predicate_ | predicate: Callable[[list[str]], bool] | [:] |
| ifheaderselse | Applies quotation if list of column headers fulfills _predicate_, otherwise applies second quotation | predicate: Callable[[list[str]], bool] | [:] |
| map | Applies quotation in groups of _every_ | every: int \| None = None | [:] |
| partial | Pushes stack columns to the front of quotation |  | [-1:] |
| repeat | Applies quotation _times_ times | times: int = 2 | [:] |

### Cumulative

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| cadd | Addition |  | [-1:] |
| cavg | Arithmetic average |  | [-1:] |
| cdif | Lagged difference |  | [-1:] |
| clag | Lag |  | [-1:] |
| cmax | Maximum |  | [-1:] |
| cmin | Minimum |  | [-1:] |
| cmul | Multiplication |  | [-1:] |
| cret | Lagged return |  | [-1:] |
| cstd | Standard deviation |  | [-1:] |
| csub | Subtraction |  | [-1:] |
| cvar | Variance |  | [-1:] |

### Data cleanup

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| ffill | Fills nans with previous values, looking back _lookback_ before range and leaving trailing nans unless not _leave_end_ | lookback: int = 10, leave_end: bool = True | [:] |
| fill | Fills nans with _value_  | value: float | [:] |
| fillfirst | Fills first row with previous non-nan value, looking back _lookback_  before range | lookback: int = 5 | [-1:] |
| join | Joins two columns at _date_ | date: datelike | [-2:] |
| sync | Align available data by setting all values to NaN when any values is NaN |  | [:] |
| zero_first | Changes first value to zero |  | [-1:] |
| zero_to_na | Changes zeros to nans |  | [-1:] |

### Header manipulation

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| halpha | Set headers to alphabetical values |  | [:] |
| happly | Apply _header_func_ to headers_ | header_func: Callable[[str], str] | [:] |
| hformat | Apply _format_spec_ to headers | format_spec: str | [:] |
| hindex | Slice headers from _start_ to _stop_ | start: int \| None, stop: int \| None | [:] |
| hreplace | Replace _old_ with _new_ in headers; set _regex=True_ for regex replacement | old: str \| re.Pattern, new: str = '', regex: bool = False, flags: int = 0 | [:] |
| hset | Set headers to _*headers_  |  | [:] |
| hsetall | Set headers to _*headers_ repeating, if necessary |  | [:] |

### One-for-one functions

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| abs | Absolute value |  | [-1:] |
| dec | Decrement |  | [-1:] |
| div_last | Divides all columns by the final column |  | [:] |
| sub_last | Subtracts the final column from all preceding columns |  | [:] |
| exp | Exponential |  | [-1:] |
| expm1 | Exponential minus one |  | [-1:] |
| inc | Increment |  | [-1:] |
| inv | Multiplicative inverse |  | [-1:] |
| lnot | Logical not |  | [-1:] |
| log | Natural log |  | [-1:] |
| log1p | Natural log of increment |  | [-1:] |
| neg | Additive inverse |  | [-1:] |
| ntile | Row-wise buckets | bucket_count: int = 2 | [:] |
| percentile | Row-wise percentile rank |  | [:] |
| rank | Row-wise rank |  | [:] |
| sign | Sign |  | [-1:] |
| sqrt | Square root |  | [-1:] |

### Quotation

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| q | Wraps the following words until *p* as a quotation, or wraps _quoted_ expression as a quotation |  | [-1:0] |

### Resample methods

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| resample_avg | Sets periodicity resampling method to avg |  | [:] |
| resample_first | Sets periodicity resampling method to first |  | [:] |
| resample_firstnofill | Sets periodicity resampling method to first |  | [:] |
| resample_last | Sets periodicity resampling method to last |  | [:] |
| resample_lastnofill | Sets periodicity resampling method to last with no fill |  | [:] |
| resample_max | Sets periodicity resampling method to max |  | [:] |
| resample_min | Sets periodicity resampling method to min |  | [:] |
| resample_sum | Sets periodicity resampling method to sum |  | [:] |
| set_periodicity | Changes column periodicity to _periodicity_, then resamples | periodicity: str \| Periodicity | [-1:] |
| set_start | Changes period start to _start_, then resamples | start: datelike \| int | [-1:] |

### Reverse Cumulative

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| rcadd | Addition |  | [-1:] |
| rcavg | Arithmetic average |  | [-1:] |
| rcdif | Lagged difference |  | [-1:] |
| rclag | Lag |  | [-1:] |
| rcmax | Maximum |  | [-1:] |
| rcmin | Minimum |  | [-1:] |
| rcmul | Multiplication |  | [-1:] |
| rcret | Lagged return |  | [-1:] |
| rcstd | Standard deviation |  | [-1:] |
| rcsub | Subtraction |  | [-1:] |
| rcvar | Variance |  | [-1:] |

### Rolling Window

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| ewm_mean | Exponentially-weighted moving average | window: int = 2 | [-1:] |
| ewm_std | Exponentially-weighted standard deviation | window: int = 2 | [-1:] |
| ewm_var | Exponentially-weighted variance | window: int = 2 | [-1:] |
| radd | Addition | window: int = 2 | [-1:] |
| ravg | Arithmetic average | window: int = 2 | [-1:] |
| rcor | Correlation | window: int = 2 | [-2:] |
| rcov | Covariance | window: int = 2 | [-2:] |
| rdif | Lagged difference | window: int = 2 | [-1:] |
| rlag | Lag | window: int = 2 | [-1:] |
| rmax | Maximum | window: int = 2 | [-1:] |
| rmed | Median | window: int = 2 | [-1:] |
| rmin | Minimum | window: int = 2 | [-1:] |
| rret | Lagged return | window: int = 2 | [-1:] |
| rstd | Standard deviation | window: int = 2 | [-1:] |
| rvar | Variance | window: int = 2 | [-1:] |
| rzsc | Z-score | window: int = 2 | [-1:] |

### Row-wise Comparison

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| equal | Equal to | ignore_nans: bool = False | [-2:] |
| greater | Greater than | ignore_nans: bool = False | [-2:] |
| greater_equal | Greater than or equal to | ignore_nans: bool = False | [-2:] |
| less | Less than | ignore_nans: bool = False | [-2:] |
| less_equal | Less than or equal to | ignore_nans: bool = False | [-2:] |
| not_equal | Not equal to | ignore_nans: bool = False | [-2:] |

### Row-wise Reduction

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| add | Addition | ignore_nans: bool = False | [-2:] |
| avg | Arithmetic average | ignore_nans: bool = False | [-2:] |
| coalesce | Returns the first non-nan value across selected columns for each row |  | [:] |
| div | Division | ignore_nans: bool = False | [-2:] |
| max | Maximum | ignore_nans: bool = False | [-2:] |
| med | Median | ignore_nans: bool = False | [-2:] |
| min | Minimum | ignore_nans: bool = False | [-2:] |
| mod | Modulo | ignore_nans: bool = False | [-2:] |
| mul | Multiplication | ignore_nans: bool = False | [-2:] |
| pow | Power | ignore_nans: bool = False | [-2:] |
| std | Standard deviation | ignore_nans: bool = False | [-2:] |
| sub | Subtraction | ignore_nans: bool = False | [-2:] |
| var | Variance | ignore_nans: bool = False | [-2:] |

### Row-wise Reduction Ignoring NaNs

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| nadd | Addition | ignore_nans: bool = False | [-2:] |
| navg | Arithmetic average | ignore_nans: bool = False | [-2:] |
| ndiv | Division | ignore_nans: bool = False | [-2:] |
| nmax | Maximum | ignore_nans: bool = False | [-2:] |
| nmed | Median | ignore_nans: bool = False | [-2:] |
| nmin | Minimum | ignore_nans: bool = False | [-2:] |
| nmod | Modulo | ignore_nans: bool = False | [-2:] |
| nmul | Multiplication | ignore_nans: bool = False | [-2:] |
| npow | Power | ignore_nans: bool = False | [-2:] |
| nstd | Standard deviation | ignore_nans: bool = False | [-2:] |
| nsub | Subtraction | ignore_nans: bool = False | [-2:] |
| nvar | Variance | ignore_nans: bool = False | [-2:] |

### Stack Manipulation

| Word | Description | Parameters | Column Indexer |
|------|-------------|------------|----------------|
| drop | Removes selected columns |  | [-1:] |
| dup | Duplicates columns |  | [-1:] |
| hsort | Sorts columns by header |  | [:] |
| id | Identity/no-op |  | [:] |
| interleave | Divides columns in _parts_ groups and interleaves the groups | parts: int = 2 | [:] |
| keep | Removes non-selected columns |  | [:] |
| nip | Removes non-selected columns, defaulting selection to top |  | [-1:] |
| pull | Brings selected columns to the top |  | [:] |
| rev | Reverses the order of selected columns |  | [:] |
| roll | Permutes selected columns |  | [:] |
| swap | Swaps top and bottom selected columns |  | [-2:] |
