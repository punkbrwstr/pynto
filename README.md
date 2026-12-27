![pynto logo](resources/pynto.png)

## pynto: Data analysis in Python using stack-based programming

pynto is a Python package that lets you manipulate a data frame as a stack of columns, using the the expressiveness of the [concatenative](https://en.wikipedia.org/wiki/Concatenative_programming_language)/[stack-oriented](https://en.wikipedia.org/wiki/Stack-oriented_programming) paradigm.

## How does it work?

With pynto you chain together functions called _words_ to formally specify how to calculate each column of your data frame.  The composed _words_ can be lazily evaluated over any range of rows to create your data frame.

_Words_ add, remove or modify columns.  They can operate on the entire stack or be limited to certain columns using a _column indexer_.  Composed _words_ will operate in left-to-right order, with operators following their operands in _postfix_ (Reverse Polish Notation) style.  More complex operations can be specified using _quotations_, anonymous blocks of _words_ that do not operate immediately, and _combinators_, higher-order words that control the execution of _quotations_.


## What does it look like?
Here's a program to calculate deviations from moving average for each column in a table using the _combinator_/_quotation_ pattern.
```
>>> import pynto as pt
>>> ma_dev = (                             # create a pynto expression by concatenating words
>>>     pt.load('stock_prices')            # append columns to stack from the built-in database
>>>     + ~(pt.dup + pt.ravg(20) + pt.sub) # quotation: copy column, calc moving avg, subtract
>>>     + pt.map                           # use the map combinator to apply the quotation
>>> )                                      # to each column in the stack
>>>
>>> df = ma_dev.rows['2021-06-01':]        # evaluate over a range of rows to get a DataFrame
>>> pt.db['stocks_ma_dev'] = df            # save the results back to the database
```

## Why pynto?

- **Expressive** — Compose small, reusable operations into complex calculations using Python and combinatory logic.
- **Lazy** — Define calculations once and evaluate them over any date range. pynto automatically includes the history needed for rolling averages, lags and other calculations.
- **Fast** — A native C engine optimizes computation graphs, reuses shared results and limits evaluation to the data needed.
- **Batteries included** — Store and incrementally update time series in the built-in database.
- **Interoperable** — Work directly with pandas DataFrames and NumPy arrays.

## Get pynto
```
pip install pynto
```

## Native execution

Built-in Word interpretation, column-graph planning, range specialization, and
numerical execution use the `pynto._native` C extension. The public composition,
indexing, vocabulary, ndarray, and DataFrame APIs are unchanged. Existing custom
Words and Columns still work through Python graph-building and execution bridges;
overridden methods and replaced callables are not silently treated as built-ins.
There is no silent Python-evaluator fallback when the extension is missing.

There is one implementation of built-in Word and Column operations, in C.
Their Python methods are compatibility shims, including when custom subclasses
call `super().operate()`. These calls use existing callback buffers rather than
rebuilding or re-evaluating upstream graphs. Custom `operate`, `compute`, range,
bounds, quotation, header, and generator hooks remain supported. Arbitrary Python
operation callables retain the necessary callback adapters; the complete Python
evaluator and duplicate built-in numerical implementations are not retained.
Use fixed historical commits for comparison benchmarks, not a second maintained
execution engine.

The computation core uses C11, CPython's buffer protocol, and the platform math
library. It does not import NumPy, link against its C API, or require its headers
to build. NumPy and pandas remain Python compatibility dependencies for public
results, pandas inputs, custom callbacks, the existing seeded RNG, and NumPy's
version/CPU-dependent unstable ordering of rank ties. Bottleneck is no longer a
runtime dependency; it is an optional development oracle. Its notice is included
in `src\pynto\_c\Bottleneck-LICENSE.txt`.

### Graphs, storage, and ownership

The engine builds native node, edge, group, task, and schedule arrays. Bounds
inference and built-in dependency/range traversal are iterative, including
expressions deeper than Python's recursion limit. A task is specialized by its
node, range, periodicity, and resampler; different cumulative histories are not
incorrectly merged. Identical source requests are deduplicated separately.

Python Column dataclasses are still created eagerly as mutable metadata facades.
This intentionally preserves existing constructor, subclass, introspection, and
custom-Word behavior rather than introducing incompatible lazy proxy objects.
Numerical data and native execution do not recurse through those facades.

After specialization, the planner calculates last uses and allocates an aligned,
liveness-reused scratch/workspace arena. **Plan peak simultaneously live storage,
not the sum of all intermediates.** Final results have a separate allocation so
retaining one result does not retain the scratch arena. Eligible producers write
directly into dense, writable, column-major float64 result columns. Contiguous
loops have compiler-vectorizable fast paths; recurrences and sorting are not
promised to vectorize. Pure native numerical spans release the GIL, without
introducing internal worker threads or fast-math reassociation.

| Boundary | Copy behavior |
| --- | --- |
| Full-cover little-endian float64 database input | Borrow the response buffer and retain its owner. |
| Native intermediates | Pass column views, without concatenating input matrices. |
| Native result to ndarray/DataFrame | Wrap the result owner; DataFrame construction requests no copy. |
| Conversion, padding, resampling, immutable sources, duplicated outputs | Materialize where needed for the existing dense, writable API. |
| Python callbacks | Preserve isolated `input_values` temporaries and pin exposed upstream/output storage, including transitively retained views. |

Saved int64/bool data still becomes float64 when evaluated as a Word; direct
database reads retain their existing stored dtype. Arbitrarily aligned byte
buffers are read safely. Source, callback, and result owners remain alive for
their exported views.

Legacy grouped missing-data semantics are retained: `pt.cadd.cols[:]` filters
complete rows across the whole group, whereas `~pt.cadd + pt.map` accumulates
each column independently. Window history, statistical conventions, EW behavior,
and NumPy floating-point warning/callback policies are preserved. Two unsafe
reference behaviors are corrected: leading pandas padding initializes every
column, and grouped `set_start` handles all columns rather than failing a shape
assignment. Native range ordinals are checked and currently limited to
`+/-4,000,000` for calendar-arithmetic safety.

There are no cross-evaluation plan/data caches: Words, source metadata, and input
frames are mutable. Concurrent mutation of an input is not made safe by releasing
the GIL. Plan caching needs invalidation/versioning; fusion, CPU-specific dispatch,
parallel scheduling, and a public read-only columnar result API are separate
design decisions.

### Native Redis and SQLite storage

Database metadata, binary range reads, typed column assembly, writes, deletes,
and evaluator source I/O now run in C. Redis uses hiredis; SQLite uses libsqlite3
directly, including prepared statements and incremental BLOB I/O. Pandas input
and index normalization remain Python. Implementation entry points are in
`src\pynto\_c\storage_redis.c`, `storage_sqlite.c`, `metadata.c`,
`database_ops.c`, and `storage_write.c`.

The existing database and connection interfaces remain available:

```python
import pynto as pt

pt.use_sqlite(path=r"C:\data\pynto.sqlite3")  # also accepts ":memory:"
# Or: pt.use_redis(host="localhost", port=6379, db=0)

groups = pt.db.get_metadata_many(["prices#close", "prices#open", "prices#close"])
print(pt.db.connection.stats())
```

`PYNTO_DATABASE=redis` or `sqlite` selects the backend at import time. Existing
Redis host/port/password/path settings and `PYNTO_SQLITE_PATH` still work; explicit
selection avoids ambiguity when both are configured. Selecting a database does
not switch the Word execution engine, migrate data, or copy data between backends.
The existing Redis/SQLite copy and sync helpers remain available.

`copy_data(source, destination)` transfers packed metadata and raw column blobs,
without creating pandas frames or converting numerical values. Built-in backends
transfer batches of up to 100 columns through C, retaining source reply buffers
until the destination transaction finishes. Copies preserve data-key UUIDs,
current or legacy metadata layouts, timestamps, individual column ranges/types,
and exact float/int/bool bytes. Matching destination columns are replaced and
their obsolete data keys removed; destination-only columns remain unless
`clear=True`. Clearing the same connection or a recognized database alias is
rejected.

`sync_data` uses the same raw path for new frames/columns and appends only missing
tail bytes to existing columns. Existing destination UUIDs and earlier data are
retained; append updates patch the stop and update timestamp in the original
metadata layout. Custom connections keep a raw-byte Python compatibility path,
not a pandas fallback. The convenience copy/sync helpers close the connections
they create.

`auxiliary_prefix="i2:"` additionally merges matching hashes and zero-score
lexical sorted sets. Keys, hash fields/values, and set members stay binary;
`auxiliary_prefix=""` selects all such auxiliary keys. The reserved `p2m` index
is handled with column metadata, never as an auxiliary set. This is a Pynto-data
transfer, not a general Redis dump: unrelated string keys, TTLs, and pub/sub are
not copied. Transfers are not whole-database snapshots; pause writers for a
consistent backup. Column lengths are checked before each destination batch,
but previously completed batches are not rolled back if a later batch fails.

`Db.get_metadata_many(keys)` returns one ordinary list of independently mutable
Metadata objects per input, preserving input order and duplicates. Missing keys
raise in input order. Covered/repeated queries are deduplicated and current/legacy
metadata lookups are sent in bounded groups of at most 512 prefix queries.
Ingen's MarketWord and MarketIndex use bulk metadata; static whole-hash reads
deduplicate and pipeline their requests. Financial calculations are unchanged.

Redis keys and records have not migrated: `p2m` still contains packed metadata,
data keys are `b'p2d:' + UUID.bytes`, and the 270-byte current and 558-byte legacy
little-endian layouts remain readable. Float64, int64, bool, ordinals, UUIDs, and
timestamps retain their binary representation. Existing SQLite `data`,
`set_members`, and `hash_values` tables remain readable. Unsupported schemas fail
without dropping data; the old destructive schema-replacement behavior is not
retained. Partial prepends preserve the existing tail, and overwrite input is
validated before existing records are removed.

`pynto.connection`, `Db.connection`, batches/pipelines, hashes, lexical sets, and
the public connection methods used by Ingen are retained as thin facades. Custom
connections, subclasses, replaced methods, and `_req` hooks retain the Python
compatibility path rather than being bypassed by native evaluation.

Ordinary Redis database traffic uses `transport == "native-hiredis"`. redis-py
remains for pub/sub, forwarded compatibility methods, and settings outside the
native transport, such as a custom TLS connection class, RESP3, or decoded
responses. These settings select `transport == "redis-py"` and expose
`compatibility_reason`; selection is also logged. There is no supported
whole-package Python-storage switch and no silent fallback for a missing C
extension. Installing the Python `hiredis` package is unnecessary.

Redis contexts are pooled without sharing in-flight connections; failed contexts
are discarded without replaying ambiguous writes. Write batches use MULTI/EXEC,
whose runtime errors **do not roll back** other successful commands. SQLite
batches use checked transactions and a per-store lock. Blocking I/O releases
the GIL. Redis idle pools reset after fork; inherited SQLite handles and Redis
forks during active I/O are rejected rather than used unsafely.

Contiguous column-major writes avoid a Python `tobytes()` staging copy. Native
reads retain Redis reply owners or SQLite-owned buffers; SQLite statement pointers
never escape. A single full-cover column can transfer its read buffer into the
writable result. Dense multi-column results, padding, dtype/endian conversions,
and strided writes can require assembly/copies. Socket/RESP processing and SQLite
internal transfers are not zero-copy. `connection.stats()` reports commands,
batches, received bytes, I/O time, connections, write/result copies, and borrowed
result bytes; these counters do not count every library or pandas allocation.

### Metadata caching

By default saved-key metadata prefetch stops at Word and header callbacks.
For a short read operation such as building a report, use an explicit scope
to share metadata across evaluations of different expressions.

```python
with pt.metadata_cache():
    prices = pt.load('prices')
    returns = (prices + pt.rret.cols[:]).all
    volatility = (prices + pt.rstd(20).cols[:]).all
```

The native Redis and SQLite paths reuse column descriptions for the same
database and key. Every evaluation reads numerical values again. Pynto
assignments, deletes, copies and syncs invalidate the current caches. Changes
from other processes or raw database commands can leave stale column IDs or
date bounds until the scope ends. Keep scopes short and treat metadata as
read-only. A compiled evaluator retains its own stack beyond the scope.

**AWS support is removed:** S3, DynamoDB, SQS, their selectors/copy helpers, AWS
environment selection, and boto3/botocore dependencies are gone. Explicit removed
backend/message-bus selections fail clearly. Redis messaging remains compatible.
Migrate any required AWS data using an older release before upgrading.

### Building and validation

Normal wheel installs need no compiler. Source builds use standard setuptools /
PEP 517 and require Python development headers plus MSVC C++ Build Tools on
Windows, GCC/Clang on Linux, or Apple's command-line tools on macOS. Cython,
CMake, BLAS, OpenMP, and NumPy build headers are not required.

Default wheels statically include hiredis 1.5.1 and SQLite 3.55.0. Default source
builds compile the pinned sources already in `vendor`; they do not download C
libraries or require separate hiredis/SQLite installations or pkg-config.
`vendor\manifest.json` records upstream revisions, archive checksums, and file
hashes. Hiredis's BSD notice and SQLite's public-domain notice accompany the
distribution. Verify the pinned inputs offline with:

```powershell
python tools\verify_vendor.py
```

System linkage is an explicit opt-in with `PYNTO_USE_SYSTEM_LIBS=1`. On POSIX it
requires pkg-config entries for hiredis >= 1.2 and SQLite >= 3.34. On Windows,
provide directories containing `hiredis.h`, `sqlite3.h`, `hiredis.lib`, and
`sqlite3.lib`, for example:

```powershell
$env:PYNTO_USE_SYSTEM_LIBS = "1"
$env:PYNTO_HIREDIS_INCLUDE_DIR = "C:\deps\include\hiredis"
$env:PYNTO_HIREDIS_LIBRARY_DIR = "C:\deps\lib"
$env:PYNTO_SQLITE_INCLUDE_DIR = "C:\deps\include"
$env:PYNTO_SQLITE_LIBRARY_DIR = "C:\deps\lib"
python -m pip install .
```

Missing requested files/versions fail instead of silently switching to vendored
libraries. SQLite must also be thread-safe at runtime. System dynamic libraries,
if selected, must be available to the OS loader. Changing linkage/sanitizer flags
in a reused developer build directory requires a forced rebuild or fresh build
directory. Windows explicit library linkage is smoke-tested separately; the
Linux system-library CI job uses distribution development packages.

Windows x64 source/wheel installations have been exercised with standard-GIL
CPython 3.12, 3.13, and 3.14, including clean environments without Bottleneck.
The wheel workflow configures those Python versions for Windows x64, Linux
x86_64/aarch64, and macOS Intel/Apple Silicon. Linux/macOS jobs are configured,
not locally verified. PyPy, 32-bit, free-threaded CPython, and Windows ARM64 are
not part of the initial wheel matrix.

Development commands, shown for PowerShell:

```powershell
python -m pip install -e ".[dev]"
python tests\run_suite.py
python -m build
```

The suite runner uses disposable SQLite storage, including for the original
database-writing tests. Setting `PYNTO_TEST_REDIS=1` additionally enables a live
Redis round trip using unpredictable namespaced keys and exact cleanup; it does
not redirect the ordinary tests to Redis. Connection credentials come from the
existing environment settings.

`PYNTO_VECTOR_REPORT=1` enables compiler vectorization diagnostics.
`PYNTO_SANITIZE=1` enables MSVC AddressSanitizer or GCC/Clang address/undefined
behavior instrumentation. Sanitized runs need the corresponding runtime loader
setup and `PYTHONMALLOC=malloc`; the workflow demonstrates the Linux setup.
MSVC AddressSanitizer has also been exercised locally.

### Benchmarking

```powershell
python benchmarks\run.py --workload synthetic --rows 3000 --repeat 5
python benchmarks\run.py --workload amova --ingen-src ..\ingen\src --rows 21 --repeat 3
```

Other workload names are `macro-inputs`, `macro-country`, `macro-eco`,
`macro-assets`, and `macro-forecast`. The Ingen checkout is a benchmark consumer,
not a package dependency; its storage-call batching changes do not rewrite the
models. Provider downloads and ordinary database writes are blocked by the
harness. It calls workload factories directly, not library update jobs.

For deterministic comparisons, capture the original implementation's inputs with
`--repeat 1 --record-reads <reads.json> --snapshot <expected.npz> --output <capture.json>`.
Then run each implementation with `--replay-reads <reads.json>`,
`--compare <expected.npz>`, and `--compare-report <capture.json>`. Select the
archived reference source using `PYTHONPATH`, clearing it for the native run.
Replay uses JSON/base64 data, not unpickling; unknown reads fail rather than
falling back to the live database. Capture rejects a source that changes between
identical reads. **Captured reads and numeric snapshots contain private financial
data: keep them outside the repository.** Clock-sensitive queries may require a
new capture when the evaluation date changes.

`--replay-reads` exercises an opaque Python connection and is useful for Word
compatibility, but does not measure native storage/evaluator I/O. New format-2
captures also record request arguments. Use `--replay-sqlite <reads.json>` to seed
a disposable SQLite database from those exact responses and exercise the trusted
native path. Seeding checks overlapping ranges and captured responses; an exact
native read allowlist rejects uncaptured reads, including zero-filled gaps.
Old format-1 captures remain usable with `--replay-reads` only. Baseline/native
seeded comparisons can share the format-2 input.

Use `--native-redis` for read-only native Redis measurements and `--compare` to
check the numeric snapshot. This mode reports actual native storage counters
without wrapping the database connection and disabling its fast path. Live Redis
is uncontrolled: a service/source change must not be confused with an
implementation difference. Harness read-only guards are not a server ACL or a
security sandbox; use read-only Redis credentials when stronger isolation is
required.

The separate synthetic storage benchmark writes only unpredictable namespaced
keys, verifies its results, and checks exact cleanup. SQLite uses a temporary file:

```powershell
python benchmarks\storage.py --backend sqlite --rows 2048 --columns 256 --repeat 5
python benchmarks\storage.py --backend redis --rows 2048 --columns 256 --repeat 5
```

Reports distinguish live/capture/replay I/O, workload import/setup time, factory time,
evaluation time, first-call and warmed latency, individual native stages,
transport commands/payloads, process RSS, source versions, and native
allocation/copy counters. Copies counted by C
do not include every NumPy/pandas/custom-callback adapter allocation. In replay,
"transport" measures local lookup/decoding, not Redis or network performance.

For the monthly eco/assets/forecast endpoints, the harness clips `range_func`
to the requested periods and scopes the forecast's otherwise unrestricted
`.all` mean evaluation to the same range. Risk still includes the model's
750-business-day lookback. The forecast's pandas EW covariance and SciPy CDF
remain unchanged and must not be attributed to native Pynto kernels.

### Historical Word-engine results, before native storage

Measurements on Windows x64, Intel Core i7-14700T, CPython 3.13.5, NumPy 2.5.5,
pandas 3.1.2, and MSVC 19.50 (`/O2 /std:c11 /fp:precise`). The reference is commit
`627d743` with Bottleneck 1.6.1. Values below are medians of five public-call
samples after workload imports, including factory construction and evaluation.
Original/native processes were alternated by workload. All replay results match
the same captured values, NaN positions, labels, and metadata versions
(`rtol=1e-9`, `atol=1e-11`).

| Workload | Result shape | Reference | Native | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Synthetic, in-memory | 3000 x 32 | 70.88 ms | 7.14 ms | 9.92x |
| Amova, replay | 1 x 10314 | 1.583 s | 0.722 s | 2.19x |
| Amova, replay | 21 x 10314 | 1.633 s | 0.730 s | 2.24x |
| Amova, replay | 252 x 10314 | 1.724 s | 0.769 s | 2.24x |
| Macro inputs, replay | 21 x 200 | 20.47 ms | 8.26 ms | 2.48x |
| Macro country, replay | 252 x 160 | 45.74 ms | 18.33 ms | 2.50x |
| Macro eco, replay | 21 x 88 | 35.42 ms | 17.45 ms | 2.03x |
| Macro assets, replay | 21 x 1024 | 148.10 ms | 55.96 ms | 2.65x |
| Whole scoped macro forecast, replay | 1344 x 66 | 846.34 ms | 730.89 ms | 1.16x |

With live Redis, three-sample Amova medians were **17.575 s reference versus
16.615 s native**, about a 5.5% latency reduction. These are uncontrolled live
timings, not identical-input numerical comparisons: source data changed during
the investigation, which is why parity uses replay. Roughly 15.8 s remained in
transport; profiling found 1,151 sequential Ingen market-metadata lookups.
These measurements identified serial metadata calls as the next bottleneck.
At this stage Ingen and Redis transport were unchanged; the native-storage
measurements below include the subsequent batching and transport work.

The 21-row replay used 27,028 specialized tasks, a 116,032-byte scratch/workspace
arena, and a separate 1,732,752-byte result. Representative counters were
1,240,248 borrowed source bytes, 650,936 source-materialization bytes, and
385,056 final-copy bytes. The 252-row run used 804,416 scratch/workspace bytes
for a 20,793,024-byte result. Its peak process RSS fell from about 418 MiB to
352 MiB. The one-row run instead used about 5 MiB more peak RSS for native graph
metadata: tiny ranges are not guaranteed a process-memory win.

About 0.069 s of the native scoped forecast's 0.731 s was inside Pynto
evaluations; the remaining model/pandas/SciPy work limits whole-model gains.
First-call samples, workload setup, process RSS, and stage details are retained
in the local JSON reports rather than conflated with these medians.

### Native-storage results

These compare the C Word engine with Python storage at **`413d5ab`**, not the
older all-Python baseline above, against native storage plus focused Ingen
batching. The Windows/compiler/Python setup is the same. Both versions consume
the same fresh captured inputs; values, NaNs, and labels match frozen outputs
(`rtol=1e-9`, `atol=1e-11`). Seeded SQLite uses five public-call samples. Live Redis
uses five for macro-country and three for Amova; live timings are separate,
uncontrolled service/network observations, although their outputs also match.

| Read path | Workload and shape | Python storage median | Native storage median | Exchange groups |
| --- | --- | ---: | ---: | ---: |
| Seeded SQLite | Amova, 252 x 10314 | 1.326 s | 0.979 s | 1152 -> 8 |
| Seeded SQLite | Macro-country, 252 x 160 | 19.33 ms | 24.78 ms | 2 -> 9 |
| Live Redis | Amova, 252 x 10314 | 17.210 s | 1.082 s | 1152 -> 8 |
| Live Redis | Macro-country, 252 x 160 | 66.11 ms | 172.79 ms | 2 -> 9 |

Seeded Amova first/warmed times were 1.187/1.396 s before and 0.848/0.993 s after;
live Amova was 17.442/17.167 s before and 1.278/1.003 s after. Seeded country was
26.00/19.22 ms before and 24.78/25.82 ms after; live country was 146.67/64.61 ms
before and 258.04/172.31 ms after. "Warmed" is the median excluding the first call.

Amova's reduction in sequential waits produces about **15.9x** lower median live
latency and **1.35x** for seeded SQLite. Commands fall from 8,079 to 7,545 and
received payload from 16.4 MB to 15.2 MB. This is chiefly batching, not a claim
that replacing a parser alone produces that gain.

**Macro-country regresses.** The previous engine reused metadata across eight
arbitrary header callbacks. Native storage deliberately rechecks it, because
callbacks can overwrite a frame and change its UUIDs. That changes exchange
groups from two to nine and increases payload from 632 KB to 1,010 KB. A
regression test verifies callback writes are observed. The unsafe cache was not
restored, and the financial model was not modified to hide the regression.

For context, seeded Amova peak process RSS was approximately 364 -> 372 MiB;
country was 217 -> 209 MiB. Native storage is not a universal process-memory
reduction. Reports retain per-evaluation graph/build, source-I/O, execution,
scratch/result, and copy counters instead of attributing the full public-call
time to C kernels.

The namespaced 2048 x 256 float64 microbenchmark (4 MiB, five samples) measured:

| Operation | Python SQLite | Native SQLite | Python Redis | Native Redis |
| --- | ---: | ---: | ---: | ---: |
| Upsert | 59.90 ms | 52.23 ms | 1087.54 ms | 284.01 ms |
| Metadata, 272 requested / 256 unique columns | 4.94 ms | 4.45 ms | 3768.74 ms | 28.23 ms |
| Whole frame read | 11.76 ms | 7.41 ms | 113.81 ms | 204.70 ms |
| Single column read | 0.66 ms | 0.54 ms | 26.92 ms | 27.13 ms |
| 256 whole hashes | 2.40 ms | 0.52 ms | 3372.79 ms | 14.12 ms |

Metadata exchange groups fall from 272 to one; native sends 512 current/legacy
prefix queries after deduplicating repeated keys. Representative native Redis
metadata phases were 0.12 ms planning, 26.74 ms query/I/O, and 0.57 ms decoding
and facades; SQLite was 0.10/3.53/0.63 ms. Contiguous writes reported zero staging
copy bytes, and the single-column read borrowed 16,384 bytes with no result
assembly copy. The whole-frame Redis microbenchmark regressed; these live
numbers do not establish a general read-throughput improvement.

## Reference

### The Basics

## Composing words
_Words_ are composed using the `+` operator. Each word resolves from the `pt` namespace.
```
>>> # Compose words that add a column of 10s to the stack, duplicate the column,
>>> # and then multiply the columns together
>>> ten_squared = pt.c(10) + pt.dup + pt.mul
```

## Constant literals
Add constant-value columns to the stack using `pt.c(`_value_`)`.  You can also add constants directly with `+` using numeric literals.  `pt.r(`_n_`)` adds whole number-value constant columns from 0 to _n - 1_.
```
>>> ten_squared = pt.c(10) + pt.dup + pt.mul    # using pt.c()
>>> ten_squared = 10 + pt.dup + pt.mul          # using numeric literal with +
```

## Row indexers
To evaluate your expression, you use a row indexer.  Specify rows by date range using the `.rows[`_start_`:`_stop (exclusive)_`:`_periodicity_`]` syntax. None slicing arguments default to the widest range available.  _int_ indices also work with the `.rows` indexer. `.first`, and `.last` are included for convenience.
```
>>> ten_squared.rows['2021-06-01':'2021-06-03','B']                   # evaluate over a two business day date range
                 c
2021-06-01     100.0
2021-06-02     100.0
```

When a report evaluates the same expression over several ranges, call
`.rows.compile()` or `.values.compile()` once to reuse its column stack.

```python
rows = (pt.load('prices') + pt.rret.cols[:]).rows.compile()
january = rows['2025-01-01':'2025-02-01']
february = rows['2025-02-01':'2025-03-01']
```

Each query creates a new evaluation graph and reads data again. Compilation
captures column selection, source metadata and any custom stack-building work.
Keep the evaluator local to one sequential operation and recompile if source
columns, date bounds, database or expression change. Replacing a saved frame
also requires recompilation because it assigns new storage identifiers.

## Quotations and Combinators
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

## Headers
Each column has a string header.  `hset` sets the header to a new value.  Headers are useful for filtering or arranging columns.
```
>>> (pt.c(9) + pt.c(10) + ~(pt.dup + pt.mul) + pt.map + pt.hset('a','b')).last
                 a         b
2021-06-02      81.0     100.0
```

## Column indexers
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

## Defining words
_Words_ are composed using the `+` operator.
```
>>> squared = pt.dup + pt.mul
>>> ten_squared2 = pt.c(10) + squared    # same thing
```

_Words_ can also be defined globally in the pynto vocabulary.
```
>>> pt.define['squared'] = pt.dup + pt.mul
```


### The Database

pynto has built-in database functionality that lets you save DataFrames and Series to a Redis database.  The database saves the underlying numpy data in native byte format for zero-copy retrieval.   Each DataFrame column is saved as an independent key and can be retrieved or updated on its own.  The database also supports three-dimensional frames that have a two-level MultiIndex.

```
>>> pt.db['my_df'] = expr.rows['2021-06-01':'2021-06-03']
>>> pt.load('my_df').rows[:]
              constant  constant
2021-06-01      81.0     100.0
2021-06-02      81.0     100.0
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
