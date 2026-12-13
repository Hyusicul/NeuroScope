import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_demo_cases as m  # noqa: E402


def _phantom():
    """작은 가짜 뇌: 백질(2) 안에 좌우 해마(17, 53)와 그 옆 측두각(5, 44)."""
    lab = np.full((40, 40, 40), 2, np.int16)
    z, y, x = np.ogrid[:40, :40, :40]
    for hip, horn, cz in ((17, 5, 12), (53, 44, 28)):
        lab[(z - cz) ** 2 + (y - 20) ** 2 / 2 + (x - 20) ** 2 / 4 <= 16] = hip
        lab[(z - cz) ** 2 + (y - 14) ** 2 + (x - 20) ** 2 <= 2] = horn
    vol = np.where(lab == 2, 1000.0, 700.0).astype(np.float32)
    vol[np.isin(lab, (5, 44))] = 200.0
    return vol, lab


def test_trilinear_matches_grid_and_midpoints():
    v = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    assert m._trilinear(v, np.array([[1.0, 1.0, 1.0]]))[0] == v[1, 1, 1]
    assert np.isclose(m._trilinear(v, np.array([[0.5, 0.0, 0.0]]))[0], (v[0, 0, 0] + v[1, 0, 0]) / 2)


def test_shrink_hippocampus_reduces_volume_and_keeps_outside():
    vol, lab = _phantom()
    new_vol, new_lab = m.shrink_hippocampus(vol, lab, 0.4)
    before, after = np.isin(lab, m.HIPPO).sum(), np.isin(new_lab, m.HIPPO).sum()
    assert 0.3 * before < after < 0.9 * before
    assert np.allclose(new_vol[:, :, :2], vol[:, :, :2], atol=1)  # 멀리 떨어진 곳은 그대로
    assert m.shrink_hippocampus(vol, lab, 0)[1] is not lab           # 원본을 바꾸지 않음


def test_apply_case_fills_vacated_space_with_csf():
    vol, lab = _phantom()
    spec = {"hippo_shrink": 0.4, "horn_grow_mm": 1, "vent_grow_mm": 0}
    out, new_lab, change = m.apply_case(vol, lab, spec, np.random.default_rng(0))
    vacated = np.isin(lab, m.HIPPO) & ~np.isin(new_lab, m.HIPPO)
    assert vacated.any() and change[vacated].all()
    assert np.median(out[vacated]) < 400                            # 뇌척수액처럼 어두움
    assert np.isin(lab, m.HIPPO).sum() == np.isin(_phantom()[1], m.HIPPO).sum()   # 입력 라벨 그대로


def test_csf_value_requires_ventricle():
    vol, lab = _phantom()
    assert m.csf_value(vol, lab)[0] == 200.0                       # 측뇌실이 없으면 측두각 사용
    lab[np.isin(lab, m.INF_LV)] = 2
    try:
        m.csf_value(vol, lab)
    except ValueError:
        pass
    else:
        raise AssertionError("뇌실이 없으면 ValueError")
