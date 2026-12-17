import os
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup

source = Path('src', 'pynto', '_c')
windows = sys.platform == 'win32'
compile_args = (
    ['/O2', '/std:c11', '/fp:precise', '/W3']
    if windows
    else ['-O3', '-std=c11', '-Wall', '-Wextra', '-ffp-contract=off']
)
link_args = []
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
            sources=[str(path) for path in sorted(source.glob('*.c'))],
            depends=[str(path) for path in sorted(source.glob('*.h'))],
            libraries=[] if windows else ['m'],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ]
)
