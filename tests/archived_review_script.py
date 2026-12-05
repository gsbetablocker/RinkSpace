"""Locate archived review CLI sources used by historical integration tests."""
from pathlib import Path

import pytest

from rinkspace.storage import AssetStore


def archived_script(name):
    project = Path(__file__).resolve().parents[1]
    path = AssetStore(project).event / 'history/legacy_project/scripts' / name
    if not path.is_file():
        pytest.skip(f'Historical review CLI integration requires {path}')
    return path
