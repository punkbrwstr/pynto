import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup

source = Path('src', 'pynto', '_c')
windows = sys.platform == 'win32'
vendor = Path('vendor')
sources = [str(path) for path in sorted(source.glob('*.c'))]
include_dirs = []
library_dirs = []
libraries = ['ws2_32', 'crypt32'] if windows else ['m', 'pthread']
defines = [('SQLITE_THREADSAFE', '1'), ('SQLITE_OMIT_LOAD_EXTENSION', '1')]
system_libraries = os.environ.get('PYNTO_USE_SYSTEM_LIBS') == '1'
compile_args = (
    ['/O2', '/std:c11', '/fp:precise', '/W3']
    if windows
    else [
        '-O3',
        '-std=c11',
        '-Wall',
        '-Wextra',
        '-ffp-contract=off',
        '-fvisibility=hidden',
    ]
)
link_args = []
if system_libraries:
    if windows:
        for name in ('HIREDIS', 'SQLITE'):
            include = os.environ.get(f'PYNTO_{name}_INCLUDE_DIR')
            library = os.environ.get(f'PYNTO_{name}_LIBRARY_DIR')
            if not include or not library:
                raise RuntimeError(
                    f'System {name} requires PYNTO_{name}_INCLUDE_DIR and '
                    f'PYNTO_{name}_LIBRARY_DIR'
                )
            header = 'hiredis.h' if name == 'HIREDIS' else 'sqlite3.h'
            binary = 'hiredis.lib' if name == 'HIREDIS' else 'sqlite3.lib'
            for path in (Path(include, header), Path(library, binary)):
                if not path.is_file():
                    raise RuntimeError(
                        f'Requested system {name} file not found: {path}'
                    )
            include_dirs.append(include)
            library_dirs.append(library)
        libraries += ['hiredis', 'sqlite3']
    else:
        pkg_config = shutil.which('pkg-config')
        if pkg_config is None:
            raise RuntimeError('PYNTO_USE_SYSTEM_LIBS=1 requires pkg-config')
        flags = subprocess.check_output(
            [pkg_config, '--cflags', '--libs', 'hiredis >= 1.2.0', 'sqlite3 >= 3.34.0'],
            text=True,
        )
        for flag in shlex.split(flags):
            if flag.startswith('-I'):
                include_dirs.append(flag[2:])
            elif flag.startswith('-L'):
                library_dirs.append(flag[2:])
            elif flag.startswith('-l'):
                libraries.append(flag[2:])
            else:
                compile_args.append(flag)
                link_args.append(flag)
else:
    include_dirs += [str(vendor / 'hiredis'), str(vendor / 'sqlite')]
    sources += [
        str(vendor / 'hiredis' / f'{name}.c')
        for name in ('alloc', 'async', 'hiredis', 'net', 'read', 'sds', 'sockcompat')
    ]
    sources.append(str(vendor / 'sqlite' / 'sqlite3.c'))
if sys.platform.startswith('linux'):
    link_args.append('-Wl,-Bsymbolic')
if os.environ.get('PYNTO_SANITIZE') == '1':
    if windows:
        compile_args += ['/GL-', '/fsanitize=address', '/Z7']
        link_args += ['/DEBUG']
    else:
        compile_args += [
            '-g',
            '-fsanitize=address,undefined',
            '-fno-omit-frame-pointer',
        ]
        link_args += ['-fsanitize=address,undefined']
if os.environ.get('PYNTO_VECTOR_REPORT') == '1':
    compiler = os.environ.get('CC') or sysconfig.get_config_var('CC') or ''
    compile_args += (
        ['/Qvec-report:2']
        if windows
        else ['-Rpass=loop-vectorize']
        if 'clang' in compiler or sys.platform == 'darwin'
        else ['-fopt-info-vec-optimized']
    )

setup(
    ext_modules=[
        Extension(
            'pynto._native',
            sources=sources,
            depends=[str(path) for path in sorted(source.glob('*.h'))],
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            libraries=libraries,
            define_macros=defines,
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ]
)
