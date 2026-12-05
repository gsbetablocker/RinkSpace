"""Frozen local coordinates survive BLAS rounding without weakening identity."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from rinkspace.domain.shape_chart import (
    compile_shape_local_chart, load_shape_local_charts, validate_shape_local_chart,
)


CATALOG = Path(__file__).resolve().parents[1] / 'events/ankara_2026/scene/ad7/local_charts.json'


def rehash(chart):
    payload = {key:value for key, value in chart.items() if key != 'revision'}
    chart['revision'] = hashlib.sha256(json.dumps(payload, sort_keys=True,
        separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def chart_fixture():
    # The archived T outline has a rank-two basis; rebuilding it exercises
    # dot-product reduction order rather than only an exact rank-one vector.
    charts = json.loads(CATALOG.read_text(encoding='utf-8'))['charts']
    return deepcopy(next(c for c in charts if c['axes'][0]['rank'] == 2))


def test_archived_catalog_keeps_exact_saved_basis_and_revision():
    original = json.loads(CATALOG.read_text(encoding='utf-8'))['charts']
    loaded = load_shape_local_charts(CATALOG)
    assert list(loaded.values()) == original


def test_equivalent_blas_rounding_is_valid_without_rewriting_coordinates():
    original = chart_fixture()
    chart = compile_shape_local_chart(original['definition'], original['coordinate_gauge'])
    chart['u_basis'][1][0] = np.nextafter(chart['u_basis'][1][0], np.inf).item()
    chart['axes'][0]['B'] = deepcopy(chart['u_basis'])
    basis = np.asarray(chart['u_basis'])
    offset = len(chart['affine_indices'])
    expansion = np.asarray(chart['d_ambient_d_local'])
    expansion[4:7, offset:offset+len(basis)] = (basis[:, :3]-basis[:, 3:]).T
    chart['d_ambient_d_local'] = expansion.tolist()
    rehash(chart)
    before = deepcopy(chart)
    validate_shape_local_chart(chart)
    assert chart == before


def test_even_one_ulp_change_requires_the_saved_content_hash():
    chart = chart_fixture()
    chart['u_basis'][1][0] = np.nextafter(chart['u_basis'][1][0], np.inf).item()
    with pytest.raises(ValueError, match='content/revision'):
        validate_shape_local_chart(chart)


@pytest.mark.parametrize('defect', ['basis', 'basis_copy', 'expansion', 'rank'])
def test_rehashed_inconsistent_proofs_remain_rejected(defect):
    chart = chart_fixture()
    if defect == 'basis':
        chart['u_basis'][1][0] += 1e-6
        chart['axes'][0]['B'] = deepcopy(chart['u_basis'])
    elif defect == 'basis_copy':
        chart['axes'][0]['B'][1][0] = np.nextafter(chart['axes'][0]['B'][1][0], np.inf).item()
    elif defect == 'expansion':
        chart['d_ambient_d_local'][0][0] += 1e-6
    else:
        chart['axes'][0]['rank'] += 1
    rehash(chart)
    with pytest.raises(ValueError):
        validate_shape_local_chart(chart)
