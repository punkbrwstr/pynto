# Benchmarking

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

## Historical Word-engine results, before native storage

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

## Native-storage results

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
