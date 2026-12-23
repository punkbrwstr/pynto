"""Verify pinned, offline build inputs against their provenance manifest."""

import hashlib
import json
from pathlib import Path


def main() -> None:
    vendor = Path(__file__).resolve().parents[1] / 'vendor'
    manifest = json.loads((vendor / 'manifest.json').read_text(encoding='utf-8'))
    count = 0
    for library, record in manifest.items():
        root = (vendor / library).resolve()
        if not root.is_relative_to(vendor):
            raise ValueError(f'Invalid vendored library path: {library}')
        for name, expected in record['files_sha256'].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f'Missing vendored file: {library}/{name}')
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f'Vendored checksum mismatch: {library}/{name}')
            count += 1
        print(f'{library} {record["version"]}: verified')
    print(f'Verified {count} pinned source/header/license files without network access')


if __name__ == '__main__':
    main()
