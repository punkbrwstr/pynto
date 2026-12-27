# Native execution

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

## Graphs, storage, and ownership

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
