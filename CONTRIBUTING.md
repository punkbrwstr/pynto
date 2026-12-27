# Building and validation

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
