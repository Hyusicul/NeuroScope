import nibabel as nib
import numpy as np
import pytest

from ai.evans import EvansError, evans_index


def _seg(tmp_path, *, thalamus=True, noise=False, affine=None):
    """RAS 1mm 격자 (R 120, A 120, S 40). 머리 폭 100, 좌우 전각 바깥 벽 사이 30."""
    lab = np.zeros((120, 120, 40), np.int16)
    lab[10:110, 10:110, 5:35] = 2                # 머리 안 구조 (백질)
    if thalamus:
        lab[45:75, 40:50, 15:25] = 10            # 시상 (앞쪽 끝 A=49)
    lab[45:58, 55:70, 18:22] = 4                 # 왼쪽 전각 (R 45~57)
    lab[62:75, 55:70, 18:22] = 43                # 오른쪽 전각 (R 62~74) → 폭 30
    lab[50:70, 30:40, 18:22] = 4                 # 시상 뒤쪽 뇌실 (전각 아님, 폭 20)
    if noise:
        lab[30, 60, 20] = 4                      # 떨어진 1복셀 잡음 (포함하면 폭 45)
    path = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(lab, np.eye(4) if affine is None else affine), str(path))
    return path


def test_evans_basic(tmp_path):
    r = evans_index(_seg(tmp_path))
    assert r["frontal_horn_mm"] == 30.0 and r["inner_skull_mm"] == 100.0
    assert r["evans_index"] == 0.3 and r["above_cutoff"] is False
    assert r["slice"]["axis"] == 2 and 18 <= r["slice"]["slice_index"] <= 21
    (x0, _, _), (x1, _, _) = r["lines"]["frontal_horn"]
    assert (x0, x1) == (44.5, 74.5)                       # 바깥 모서리끼리
    for name, mm in (("frontal_horn", "frontal_horn_mm"), ("inner_skull", "inner_skull_mm")):
        a, b = np.array(r["lines"][name])
        assert np.linalg.norm(b - a) == pytest.approx(r[mm])   # 선 길이 = 측정값


def test_evans_ignores_small_fragments(tmp_path):
    assert evans_index(_seg(tmp_path, noise=True))["frontal_horn_mm"] == 30.0


def test_evans_independent_of_voxel_order(tmp_path):
    # 축 순서를 (L, P, S)로 뒤집어 저장해도 같은 값
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    lab = np.asarray(nib.load(str(_seg(tmp_path))).dataobj)[::-1, ::-1, :]
    path = tmp_path / "flip.nii.gz"
    nib.save(nib.Nifti1Image(np.ascontiguousarray(lab), flip), str(path))
    assert evans_index(path)["evans_index"] == 0.3


def test_evans_slice_on_reference_grid(tmp_path):
    seg = _seg(tmp_path)
    ref = tmp_path / "ref.nii.gz"   # 위아래 0.5mm 간격 원본
    nib.save(nib.Nifti1Image(np.zeros((60, 60, 80), np.float32), np.diag([2, 2, 0.5, 1])), str(ref))
    r = evans_index(seg, reference_path=ref)
    assert r["slice"]["axis"] == 2
    assert r["slice"]["slice_index"] == int(round(r["slice"]["world_si_mm"] / 0.5))


def test_evans_errors(tmp_path):
    with pytest.raises(EvansError, match="시상"):
        evans_index(_seg(tmp_path, thalamus=False))
    empty = tmp_path / "empty.nii.gz"
    nib.save(nib.Nifti1Image(np.full((10, 10, 10), 2, np.int16), np.eye(4)), str(empty))
    with pytest.raises(EvansError, match="측뇌실"):
        evans_index(empty)


def test_evans_slice_on_oblique_reference(tmp_path):
    """원본이 15도 기울어져 있어도 측정 지점(전각 가운데)을 지나는 축상면을 고르고 기운 각도를 알려 준다."""
    seg = _seg(tmp_path)
    t = np.radians(15)
    aff = np.eye(4)
    aff[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    ref = tmp_path / "oblique.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((120, 140, 140), np.float32), aff), str(ref))
    r = evans_index(seg, reference_path=ref)
    mid = np.mean(r["lines"]["frontal_horn"], axis=0)
    k = nib.affines.apply_affine(np.linalg.inv(aff), mid)[2]
    assert r["slice"]["axis"] == 2 and r["slice"]["slice_index"] == int(np.rint(k))
    assert r["slice"]["tilt_deg"] == pytest.approx(15, abs=0.1) and r["slice"]["oblique"] is True


def test_evans_interpretation_does_not_claim_hydrocephalus(tmp_path):
    from ai.evans import EVANS_NOTE_ABOVE, EVANS_NOTE_NORMAL
    r = evans_index(_seg(tmp_path))
    assert r["interpretation"] == (EVANS_NOTE_ABOVE if r["above_cutoff"] else EVANS_NOTE_NORMAL)
    assert "위축" in EVANS_NOTE_ABOVE and "구별할 수 없습니다" in EVANS_NOTE_ABOVE
