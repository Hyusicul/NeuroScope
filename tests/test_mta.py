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


from ai.mta import mta_assessment, mta_cutoff, mta_score_from_items  # noqa: E402


@pytest.mark.parametrize("items, score", [
    ((0, 0, 0), 0),
    ((1, 0, 0), 1),
    ((2, 1, 1), 2),
    ((3, 2, 2), 3),
    ((3, 3, 3), 4),
    ((3, 2, 3), 4),   # 해마 심함 → 4 (측두각 2는 3점이지만 맥락막 3은 3~4점)
])
def test_mta_score_from_consistent_items(items, score):
    r = mta_score_from_items(dict(zip(("choroid_fissure", "temporal_horn", "hippocampal_height"), items)))
    if items == (3, 2, 3):
        assert r["consistent"] is False and r["score"] == 4 and "다시 확인" in r["note"]
    else:
        assert r["consistent"] is True and r["score"] == score and r["note"] == ""


def test_mta_inconsistent_items_flagged():
    r = mta_score_from_items({"choroid_fissure": 0, "temporal_horn": 0, "hippocampal_height": 3})
    assert r["score"] == 4 and r["consistent"] is False


@pytest.mark.parametrize("bad, msg", [
    ({"choroid_fissure": 1, "temporal_horn": 0}, "빠졌"),
    ({"choroid_fissure": 4, "temporal_horn": 0, "hippocampal_height": 0}, "0~3"),
    ({"choroid_fissure": 1.5, "temporal_horn": 0, "hippocampal_height": 0}, "0~3"),
    ({"choroid_fissure": True, "temporal_horn": 0, "hippocampal_height": 0}, "0~3"),
])
def test_mta_items_rejected(bad, msg):
    with pytest.raises(MTAError, match=msg):
        mta_score_from_items(bad)


def test_mta_cutoff_and_assessment():
    assert mta_cutoff(None) is None and mta_cutoff(70) == 2 and mta_cutoff(75) == 3
    with pytest.raises(MTAError):
        mta_cutoff(0)
    normal = {"choroid_fissure": 1, "temporal_horn": 0, "hippocampal_height": 0}
    atrophy = {"choroid_fissure": 2, "temporal_horn": 1, "hippocampal_height": 1}
    r = mta_assessment(normal, atrophy, age=70)
    assert (r["left"]["score"], r["right"]["score"]) == (1, 2)
    assert r["cutoff"] == 2 and r["above_cutoff"] is True and r["asymmetry"] == 1
    assert mta_assessment(normal, atrophy, age=80)["above_cutoff"] is False
    assert mta_assessment(normal, normal)["above_cutoff"] is None


def test_slice_on_oblique_reference_passes_through_hippocampus(tmp_path):
    """원본이 R축 기준 20도 기울어져 있어도 고른 단면이 해마 중심을 지나고, 기운 각도를 알려 준다."""
    seg = _seg_with_hippocampus(tmp_path)      # 해마 중심 실제 좌표 ≈ (18, 25, 16)
    t = np.radians(20)
    aff = np.eye(4)
    aff[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    aff[:3, 3] = [0, -10, -10]
    ref = _save(tmp_path / "oblique.nii.gz", np.zeros((40, 60, 60), np.float32), aff)
    out = find_mta_slice(seg, reference_path=ref)
    assert out["axis"] == 1
    # 해마 중심을 원본 복셀로 바꾼 j와 같은 단면
    target_world = np.array([18.0, 25.0, 16.0])
    j = nib.affines.apply_affine(np.linalg.inv(aff), target_world)[1]
    assert out["slice_index"] == int(np.rint(j))
    assert out["tilt_deg"] == pytest.approx(20, abs=0.1) and out["oblique"] is True


def test_straight_reference_not_flagged_oblique(tmp_path):
    out = find_mta_slice(_seg_with_hippocampus(tmp_path))
    assert out["tilt_deg"] == 0 and out["oblique"] is False
