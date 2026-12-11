import nibabel as nib
import numpy as np
import pytest

from ai import roi_analysis as ra


def test_rect_mask_and_stats():
    img = np.arange(100, dtype=float).reshape(10, 10)
    m = ra.rect_mask(img.shape, {"x": 2, "y": 3, "w": 4, "h": 2})
    assert m.sum() == 8
    s = ra.roi_stats(img, m, pixel_area_mm2=0.25)
    vals = img[3:5, 2:6]
    assert s["n_pixels"] == 8 and s["area_mm2"] == 2.0
    assert s["mean"] == pytest.approx(vals.mean())
    assert s["std"] == pytest.approx(vals.std())
    assert s["var"] == pytest.approx(vals.var())
    assert (s["min"], s["max"]) == (vals.min(), vals.max())
    assert sum(s["histogram"]["counts"]) == 8
    assert len(s["histogram"]["edges"]) == len(s["histogram"]["counts"]) + 1


@pytest.mark.parametrize("roi, msg", [
    ({"x": 8, "y": 0, "w": 5, "h": 2}, "영상 밖"),
    ({"x": -1, "y": 0, "w": 2, "h": 2}, "영상 밖"),
    ({"x": 0, "y": 0, "w": 0, "h": 2}, "0 이하"),
    ({"x": 0, "y": 0, "w": 2}, "없습니다"),
    ({"x": 0.5, "y": 0, "w": 2, "h": 2}, "정수"),
    ({"x": "1", "y": 0, "w": 2, "h": 2}, "정수"),
])
def test_invalid_rect_rejected(roi, msg):
    with pytest.raises(ra.ROIError, match=msg):
        ra.rect_mask((10, 10), roi)


def test_label_mask_by_name_and_missing_label():
    labels = np.zeros((5, 5), int)
    labels[1, 1] = 17
    labels[2, 2] = 53
    assert ra.label_mask(labels, "hippocampus").sum() == 2
    assert ra.label_mask(labels, "hippocampus_left").sum() == 1
    with pytest.raises(ra.ROIError, match="없습니다"):
        ra.label_mask(labels, "white_matter")
    with pytest.raises(ra.ROIError, match="알 수 없는"):
        ra.label_mask(labels, "amygdala_xx")


def test_stats_rejects_mismatch_and_empty():
    with pytest.raises(ra.ROIError, match="크기"):
        ra.roi_stats(np.zeros((4, 4)), np.ones((3, 3), bool))
    with pytest.raises(ra.ROIError, match="픽셀이 없"):
        ra.roi_stats(np.zeros((4, 4)), np.zeros((4, 4), bool))


def test_compare_uses_same_histogram_bins():
    rng = np.random.default_rng(0)
    before = rng.normal(100, 10, (20, 20))
    after = before * 0.5 + 50
    m = np.ones_like(before, bool)
    c = ra.compare(before, after, m)
    assert c["before"]["histogram"]["edges"] == c["after"]["histogram"]["edges"]
    assert c["std_ratio"] == pytest.approx(0.5)


def test_cnr():
    img = np.zeros((10, 10))
    img[:, :5] = 100 + np.tile([0, 2], 25).reshape(10, 5)   # A: 평균 ~101, std 1
    img[:, 5:] = 50 + np.tile([0, 2], 25).reshape(10, 5)    # B: 평균 ~51, std 1
    a = np.zeros_like(img, bool); a[:, :5] = True
    b = ~a
    r = ra.cnr(img, a, b)
    assert r["cnr"] == pytest.approx(50.0)
    with pytest.raises(ra.ROIError, match="0이라"):
        ra.cnr(np.ones((4, 4)), np.eye(4, dtype=bool), ~np.eye(4, dtype=bool))


def test_edge_strength_higher_on_edge():
    img = np.zeros((10, 10)); img[:, 5:] = 100
    edge = np.zeros_like(img, bool); edge[:, 4:6] = True
    flat = np.zeros_like(img, bool); flat[:, :2] = True
    assert ra.edge_strength(img, edge) > ra.edge_strength(img, flat)


def test_labels_for_slice_maps_between_grids(tmp_path):
    # 분할: 1mm 격자 20^3, 한 칸에 라벨 17
    seg = np.zeros((20, 20, 20), np.int32)
    seg[10, 12, 8] = 17
    nib.save(nib.Nifti1Image(seg, np.eye(4)), tmp_path / "seg.nii.gz")
    # 원본: 2mm 격자, 축 순서는 같고 원점 이동 없음 → 분할 (10,12,8) = 원본 (5,6,4)
    ref = np.zeros((10, 10, 10), np.float32)
    nib.save(nib.Nifti1Image(ref, np.diag([2, 2, 2, 1])), tmp_path / "ref.nii.gz")
    sl = ra.labels_for_slice(tmp_path / "seg.nii.gz", tmp_path / "ref.nii.gz", axis=1, index=6)
    assert sl.shape == (10, 10)
    assert sl[5, 4] == 17 and (sl == 17).sum() == 1
    with pytest.raises(ra.ROIError, match="범위 밖"):
        ra.labels_for_slice(tmp_path / "seg.nii.gz", tmp_path / "ref.nii.gz", axis=1, index=10)


def test_white_matter_core_trims_only_cortex_side():
    labels = np.zeros((20, 20), int)
    labels[:, :4] = 3          # 피질
    labels[:, 4:16] = 2        # 백질
    labels[:, 16:] = 4         # 측뇌실
    core = ra.white_matter_core(labels, cortex_margin_px=2)
    assert not core[:, 4:6].any()        # 피질 옆 2픽셀 제거
    assert core[:, 6:16].all()           # 뇌실 옆은 유지
    with pytest.raises(ra.ROIError, match="떨어진 백질"):
        ra.white_matter_core(labels, cortex_margin_px=15)


def test_slice_pixel_area_uses_in_plane_spacing(tmp_path):
    p = tmp_path / "ref.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.diag([0.5, 0.8, 2.0, 1])), p)
    assert ra.slice_pixel_area_mm2(p, axis=1) == pytest.approx(0.5 * 2.0)   # 관상면: 좌우 × 위아래
    assert ra.slice_pixel_area_mm2(p, axis=2) == pytest.approx(0.5 * 0.8)
    with pytest.raises(ra.ROIError):
        ra.slice_pixel_area_mm2(p, axis=3)


def _phantom_pair(tmp_path, shift_mm=0.0):
    """머리(밝음) 안에 백질(밝음)과 뇌실(어두움). 분할은 같은 위치, 원본은 shift_mm만큼 어긋나게 저장."""
    img = np.zeros((60, 60, 60), np.float32)
    img[10:50, 10:50, 10:50] = 300            # 머리·백질
    img[25:35, 25:35, 25:35] = 60             # 뇌실 (어두움)
    lab = np.zeros((60, 60, 60), np.int16)
    lab[14:46, 14:46, 14:46] = 2
    lab[25:35, 25:35, 25:35] = 4
    nib.save(nib.Nifti1Image(lab, np.eye(4)), tmp_path / "seg.nii.gz")
    aff = np.eye(4)
    aff[1, 3] = shift_mm
    nib.save(nib.Nifti1Image(img, aff), tmp_path / "ref.nii.gz")
    return tmp_path / "seg.nii.gz", tmp_path / "ref.nii.gz"


def test_check_alignment_accepts_same_space(tmp_path):
    r = ra.check_alignment(*_phantom_pair(tmp_path), step=1)
    assert r["aligned"] is True and r["inside_fraction"] == 1.0 and r["csf_wm_ratio"] == pytest.approx(0.2)


def test_check_alignment_rejects_shifted_image(tmp_path):
    r = ra.check_alignment(*_phantom_pair(tmp_path, shift_mm=12), step=1)
    assert r["aligned"] is False and "사각형 ROI" in r["message"]
