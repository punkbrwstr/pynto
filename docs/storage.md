# Native Redis and SQLite storage

Database metadata, binary range reads, typed column assembly, writes, deletes,
and evaluator source I/O now run in C. Redis uses hiredis; SQLite uses libsqlite3
directly, including prepared statements and incremental BLOB I/O. Pandas input
and index normalization remain Python. Implementation entry points are in
`src\pynto\_c\storage_redis.c`, `storage_sqlite.c`, `metadata.c`,
`database_ops.c`, and `storage_write.c`.

The existing database and connection interfaces remain available:

```python
import pandas as pd
import pynto as pt

pt.use_sqlite(path=":memory:")
# Or: pt.use_redis(host="localhost", port=6379, db=0)

pt.db["prices"] = pd.DataFrame(
    {"open": [10., 11.], "close": [11., 12.]},
    index=pd.bdate_range("2026-01-05", periods=2),
)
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

## Metadata caching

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

## Migration from AWS backends

**AWS support is removed:** S3, DynamoDB, SQS, their selectors/copy helpers, AWS
environment selection, and boto3/botocore dependencies are gone. Explicit removed
backend/message-bus selections fail clearly. Redis messaging remains compatible.
Migrate any required AWS data using an older release before upgrading.
