import numpy as np
import pytest

pytest.importorskip("cv2")

from ai import image_processing as ip  # noqa: E402


def phantom(noise=10.0, seed=0):
    """밝은 원(구조) + 어두운 배경 + 잡음. 64x64."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:64, :64]
    img = np.where((yy - 32) ** 2 + (xx - 32) ** 2 < 15 ** 2, 200.0, 80.0)
    return img + rng.normal(0, noise, img.shape)


@pytest.mark.parametrize("name", ["clahe", "bilateral", "gaussian", "otsu", "quality"])
def test_apply_keeps_original_and_records_params(name):
    img = phantom()
    before = img.copy()
    res = ip.apply(img, name)
    assert np.array_equal(img, before)              # 원본 보존
    assert res["output"].shape == img.shape
    assert res["output"] is not img
    assert res["algorithm"] == name and res["version"] == ip.VERSION
    assert set(res["params"]) == set(ip.PARAM_SPECS[name])


def test_normalize_range():
    out = ip.normalize(phantom() * 7 + 1000)
    assert out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 255


def test_bilateral_and_gaussian_reduce_noise_in_flat_area():
    img = phantom(noise=15)
    flat = (slice(0, 12), slice(0, 12))  # 배경 모서리 (균일 영역)
    base = ip.apply(img, "gaussian")["input"][flat].std()
    assert ip.apply(img, "gaussian", {"sigma": 2.0})["output"][flat].std() < base
    assert ip.apply(img, "bilateral")["output"][flat].std() < base


def test_bilateral_keeps_edges_better_than_gaussian():
    img = phantom(noise=3)
    row = 32
    edge_g = np.abs(np.diff(ip.apply(img, "gaussian", {"sigma": 2.0})["output"][row])).max()
    edge_b = np.abs(np.diff(ip.apply(img, "bilateral", {"sigma_color": 25, "sigma_space": 2.0})["output"][row])).max()
    assert edge_b > edge_g


def test_clahe_boosts_faint_local_contrast():
    # 왼쪽 어두운 영역(50) 안의 약한 구조(60), 오른쪽은 밝은 영역(220): 전체 정규화로는 대비가 작음
    img = np.full((64, 64), 50.0)
    img[:, 32:] = 220
    yy, xx = np.mgrid[:64, :64]
    spot = (yy - 32) ** 2 + (xx - 14) ** 2 < 6 ** 2
    img[spot] = 60
    img += np.random.default_rng(2).normal(0, 1, img.shape)
    ring = ((yy - 32) ** 2 + (xx - 14) ** 2 < 11 ** 2) & ~spot

    def contrast(a):
        return a[spot].mean() - a[ring].mean()

    res = ip.apply(img, "clahe", {"clip_limit": 4.0, "tile_grid": 4})
    assert contrast(res["output"]) > 1.5 * contrast(res["input"])
    weak = ip.apply(img, "clahe", {"clip_limit": 0.5, "tile_grid": 4})["output"]
    assert contrast(res["output"]) > contrast(weak)


def test_otsu_threshold_bimodal():
    vals = np.concatenate([np.full(500, 50.0), np.full(500, 200.0)])
    t = ip.otsu_threshold(vals)
    assert 50 < t < 200


def test_otsu_finds_bright_spots_inside_mask_only():
    img = np.full((40, 40), 100.0)
    img[10:14, 10:14] = 250          # 마스크 안 밝은 점 (16px)
    img[30:34, 30:34] = 250          # 마스크 밖 밝은 점
    img[20, 20] = 250                # 1픽셀 잡음 → min_size로 제거
    img += np.random.default_rng(1).normal(0, 2, img.shape)
    mask = np.zeros_like(img, bool)
    mask[:25, :25] = True
    res = ip.apply(img, "otsu", {"min_size": 4}, mask=mask)
    out = res["output"].astype(bool)
    assert out[10:14, 10:14].all()
    assert not out[30:34, 30:34].any()
    assert not out[20, 20]
    assert res["extra"]["n_regions"] == 1
    assert res["extra"]["candidate_pixels"] == 16


def test_otsu_erode_removes_edge_candidates_and_rejects_empty():
    img = np.full((40, 40), 100.0)
    img[5:35, 5] = 250               # 마스크 가장자리의 밝은 띠 (경계 부분 용적 흉내)
    img[18:22, 18:22] = 250          # 마스크 안쪽 병변 후보
    img += np.random.default_rng(3).normal(0, 2, img.shape)
    mask = np.zeros_like(img, bool)
    mask[5:35, 5:35] = True
    plain = ip.apply(img, "otsu", {"min_size": 4}, mask=mask)["output"].astype(bool)
    eroded = ip.apply(img, "otsu", {"min_size": 4, "erode_px": 2}, mask=mask)["output"].astype(bool)
    assert plain[5:35, 5].any() and not eroded[5:35, 5].any()
    assert eroded[18:22, 18:22].all()
    with pytest.raises(ip.ProcessingError, match="남는 영역"):
        ip.apply(img, "otsu", {"erode_px": 5}, mask=np.pad(np.ones((4, 4), bool), 18))


def head_phantom(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:96, :96]
    img = np.where((yy - 48) ** 2 / 30 ** 2 + (xx - 48) ** 2 / 24 ** 2 < 1, 200.0, 0.0)
    return img + np.abs(rng.normal(0, 3, img.shape))


def test_ghost_ratio_rises_with_ghosting():
    img = head_phantom()
    ghosted = img.copy()
    ghosted[:, :20] += 0.05 * np.roll(img, 40, axis=1)[:, :20]   # 배경으로 번진 고스트
    clean = ip.ghost_ratio(img)["ghost_ratio_pct"]
    assert ip.ghost_ratio(ghosted)["ghost_ratio_pct"] > clean
    res = ip.apply(ghosted, "quality")
    assert res["extra"]["ghost_ratio_pct"] > clean
    assert "laplacian_variance" in res["extra"]


def test_quality_without_background_reports_reason():
    res = ip.apply(np.full((20, 20), 100.0) + np.random.default_rng(0).normal(0, 1, (20, 20)), "quality")
    assert res["extra"]["ghost_ratio_pct"] is None and "ghost_note" in res["extra"]


def test_sharpness_drops_when_blurred():
    img = phantom(noise=5)
    blurred = ip.apply(img, "gaussian", {"sigma": 3.0})["output"]
    assert ip.laplacian_variance(blurred) < ip.laplacian_variance(img)


@pytest.mark.parametrize("params, msg", [
    ({"clip_limit": 99}, "범위"),
    ({"clip_limit": "2"}, "숫자"),
    ({"tile_grid": 4.5}, "정수"),
    ({"unknown": 1}, "없는 설정값"),
])
def test_invalid_params_rejected(params, msg):
    with pytest.raises(ip.ProcessingError, match=msg):
        ip.apply(phantom(), "clahe", params)


@pytest.mark.parametrize("image", [np.zeros((4, 4, 4)), np.zeros((2, 2)), np.array([[1.0, np.nan, 1.0]] * 3)])
def test_invalid_images_rejected(image):
    with pytest.raises(ip.ProcessingError):
        ip.apply(image, "gaussian")


def test_unknown_algorithm_and_bad_mask():
    with pytest.raises(ip.ProcessingError, match="알 수 없는"):
        ip.apply(phantom(), "sobel")
    with pytest.raises(ip.ProcessingError, match="마스크"):
        ip.apply(phantom(), "otsu", mask=np.zeros((64, 64), bool))


def test_describe_lists_all_algorithms():
    names = {row["name"] for row in ip.describe()}
    assert names == set(ip.PARAM_SPECS)
