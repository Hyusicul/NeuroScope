import nibabel as nib
import numpy as np
import pytest

from ai import longitudinal as L


def _seg(tmp_path, name, shrink_head=0.0, shift=0, horn_extra=0):
    """가짜 분할: 앞뒤(y)로 긴 좌우 해마 막대(17, 53)와 그 위 측두각(5, 44). 1 mm, RAS."""
    lab = np.zeros((60, 80, 40), np.int16)
    for hip, horn, x in ((17, 5, 15), (53, 44, 45)):
        lab[x - 3:x + 3, 20 + shift:60 + shift, 15:21] = hip
        lab[x - 3:x + 3, 50 + shift:60 + shift, 21:23 + horn_extra] = horn
    if shrink_head:                               # 왼쪽 해마 앞쪽(머리, y 큰 쪽) 위쪽 일부를 지움
        cut = int(6 * shrink_head)
        lab[12:18, 47 + shift:60 + shift, 21 - cut:21] = 0
    p = tmp_path / f"{name}.nii.gz"
    nib.save(nib.Nifti1Image(lab, np.diag([1.0, 1.0, 1.0, 1.0])), str(p))
    return p


def test_same_scan_has_no_change(tmp_path):
    a = _seg(tmp_path, "a")
    r = L.compare_scans(a, a)
    assert r["flagged_count"] == 0
    assert r["left"]["hippo_change_pct"] == 0


def test_position_shift_is_ignored(tmp_path):
    """머리 위치가 달라도(앞뒤 5 mm 이동) 해마 기준으로 맞추므로 변화 없음."""
    r = L.compare_scans(_seg(tmp_path, "a"), _seg(tmp_path, "b", shift=5))
    assert r["flagged_count"] == 0


def test_focal_head_atrophy_flags_only_left_head(tmp_path):
    r = L.compare_scans(_seg(tmp_path, "a"), _seg(tmp_path, "b", shrink_head=0.5))
    left = [b for b in r["left"]["bins"] if b["flagged"]]
    assert left and all(b["region"] == "머리" for b in left)
    assert not any(b["flagged"] for b in r["right"]["bins"])
    assert r["left"]["hippo_change_pct"] < 0
    # 머리 구간의 앞뒤 좌표는 앞쪽(값이 큼)이어야 함
    assert left[0]["current_y_mm"] > r["left"]["bins"][-1]["current_y_mm"]


def test_horn_enlargement_flagged(tmp_path):
    r = L.compare_scans(_seg(tmp_path, "a"), _seg(tmp_path, "b", horn_extra=6))
    assert any("측두각 확대" in b["reasons"] for b in r["left"]["bins"])


def test_missing_hippocampus(tmp_path):
    p = tmp_path / "empty.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((10, 10, 10), np.int16), np.eye(4)), str(p))
    with pytest.raises(L.LongitudinalError):
        L.hippocampal_profile(p)


@pytest.mark.parametrize("pct,d1,d2,expected", [
    (-10.0, "20240101", "20260101", -5.13),       # 2년에 10% → 1년당 약 5.1%
    (-10.0, "20260101", "20260201", None),        # 3개월 미만
    (-10.0, None, "20260101", None),
    (-10.0, "2024xx01", "20260101", None),
    (None, "20240101", "20260101", None),
])
def test_annual_rate(pct, d1, d2, expected):
    v = L.annual_rate(pct, d1, d2)
    assert v == expected if expected is None else abs(v - expected) < 0.05
