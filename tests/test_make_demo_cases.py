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


def test_focal_shrink_only_one_side_head():
    vol, lab = _phantom()
    # 팬텀에서 앞뒤 축은 x(마지막 축)로 두고, 번호가 작은 쪽을 앞으로 본다
    _, new_lab = m.shrink_hippocampus(vol, lab, 0.7, labels=(17,), head_only=(2, 1))
    assert np.isin(new_lab, 53).sum() == np.isin(lab, 53).sum()          # 오른쪽은 그대로
    before = np.argwhere(lab == 17)[:, 2]
    after = np.argwhere(new_lab == 17)[:, 2]
    front, back = before.min(), before.max()
    mid = (front + back) / 2
    front_before, front_after = (before < mid).sum(), (after < mid).sum()
    back_before, back_after = (before > mid + 3).sum(), (after > mid + 3).sum()
    assert front_after < 0.75 * front_before                              # 앞쪽(머리)은 크게 줄고
    assert abs(back_after - back_before) < 0.1 * back_before              # 뒤쪽은 거의 그대로


class _DS:
    def __init__(self, iop):
        self.ImageOrientationPatient = iop


def test_anterior_axis_from_orientation():
    # 시상면: 열 방향이 +y(뒤쪽) → 앞뒤 축 2, 앞으로 갈수록 번호 감소
    assert m.anterior_axis([_DS([0, 1, 0, 0, 0, -1])]) == (2, 1)
    # 축상면: 행 방향(두 번째 벡터)이 +y → 축 1
    assert m.anterior_axis([_DS([1, 0, 0, 0, 1, 0])]) == (1, 1)
