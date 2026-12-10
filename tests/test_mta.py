import nibabel as nib
import numpy as np
import pytest

from ai.mta import MTAError, find_mta_slice, mta_index


def _save(path, data, affine):
    nib.save(nib.Nifti1Image(data, affine), str(path))
    return path


def _seg_with_hippocampus(tmp_path, j_range=(20, 31)):
    """RAS 1mm 격자 40^3, 좌우 해마를 j(앞뒤) 20~30에 둔다 → 중앙값 j=25."""
    data = np.zeros((40, 40, 40), dtype=np.int16)
    data[25:28, j_range[0]:j_range[1], 15:18] = 17
    data[10:13, j_range[0]:j_range[1], 15:18] = 53
    return _save(tmp_path / "seg.nii.gz", data, np.eye(4))


def test_slice_in_segmentation_space(tmp_path):
    seg = _seg_with_hippocampus(tmp_path)
    out = find_mta_slice(seg)
    assert out["axis"] == 1
    assert out["slice_index"] == 25
    assert out["world_ap_mm"] == 25.0


def test_slice_mapped_to_reference_with_other_grid(tmp_path):
    seg = _seg_with_hippocampus(tmp_path)
    # 원본: 축 순서가 (A-P, R-L, S-I)로 다르고 앞뒤 복셀 간격 0.5mm, 원점 이동
    aff = np.array([[0, 1.0, 0, 0],
                    [0.5, 0, 0, -10.0],
                    [0, 0, 1.0, 0],
                    [0, 0, 0, 1]])
    ref = _save(tmp_path / "ref.nii.gz", np.zeros((120, 40, 40), dtype=np.float32), aff)
    out = find_mta_slice(seg, reference_path=ref)
    assert out["axis"] == 0
    assert out["slice_index"] == 70  # y=25mm → (25 - (-10)) / 0.5


def test_slice_index_clipped_to_reference(tmp_path):
    seg = _seg_with_hippocampus(tmp_path)
    ref = _save(tmp_path / "small.nii.gz", np.zeros((40, 10, 40), dtype=np.float32), np.eye(4))
    assert find_mta_slice(seg, reference_path=ref)["slice_index"] == 9


def test_no_hippocampus_raises(tmp_path):
    seg = _save(tmp_path / "empty.nii.gz", np.zeros((5, 5, 5), dtype=np.int16), np.eye(4))
    with pytest.raises(MTAError):
        find_mta_slice(seg)


def test_mta_index_ratio_and_missing_values():
    out = mta_index({"hippocampus_left": 4.0, "inf_ventricle_left": 0.8,
                     "hippocampus_right": 0.0, "inf_ventricle_right": 0.5})
    assert out["left"]["ratio"] == 0.2
    assert out["right"]["ratio"] is None  # 해마 0 → 나눗셈 안 함
