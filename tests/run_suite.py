"""Run the suite against a disposable database, never the configured live database."""

import os
import tempfile
import unittest
from pathlib import Path


def main() -> None:
    with tempfile.TemporaryDirectory(prefix='pynto-tests-') as directory:
        os.environ['PYNTO_DATABASE'] = 'sqlite'
        os.environ['PYNTO_SQLITE_PATH'] = str(Path(directory, 'tests.sqlite3'))
        import numpy as np

        import pynto as pt

        np.random.seed(0)
        try:
            suite = unittest.defaultTestLoader.discover(
                str(Path(__file__).parent), pattern='test*.py'
            )
            result = unittest.TextTestRunner(verbosity=1).run(suite)
        finally:
            pt.db.connection.close()
        raise SystemExit(not result.wasSuccessful())


if __name__ == '__main__':
    main()
