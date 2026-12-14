import nibabel as nib
import numpy as np

import ai_view


def _reference(nifti_path, world_ap_mm):
    """캐시 도입 전 구현 (볼륨 전체를 읽음)."""
    img = nib.as_closest_canonical(nib.load(nifti_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    inv = np.linalg.inv(img.affine)
    center = img.affine @ np.array([*(np.array(data.shape[:3]) / 2), 1.0])
    j = int(round((inv @ np.array([center[0], world_ap_mm, center[2], 1.0]))[1]))
    j = min(max(j, 0), data.shape[1] - 1)
    sl = data[:, j, :].T[::-1, ::-1]
    lo, hi = np.percentile(sl, (1, 99.5))
    return (np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def _write(path, seed, affine):
    vol = np.random.default_rng(seed).random((20, 24, 18)).astype(np.float32) * 1000
    nib.save(nib.Nifti1Image(vol, affine), str(path))


def test_same_slice_as_before_including_non_canonical(tmp_path):
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]); lps[:3, 3] = [10, 12, -9]
    for name, affine in (("ras.nii.gz", np.eye(4)), ("lps.nii.gz", lps)):
        p = tmp_path / name
        _write(p, 0, affine)
        for y in (-30.0, 0.0, 5.4, 11.0, 99.0):
            assert np.array_equal(ai_view.coronal_image(str(p), y), _reference(str(p), y))


def test_reanalysis_overwrite_is_not_served_from_cache(tmp_path):
    p = tmp_path / "t1.nii.gz"
    _write(p, 1, np.eye(4))
    first = ai_view.coronal_image(str(p), 10.0)
    _write(p, 2, np.eye(4))
    st = p.stat()
    import os
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert not np.array_equal(ai_view.coronal_image(str(p), 10.0), first)


def test_longitudinal_compare_cache_keyed_by_mtime(monkeypatch):
    calls = []
    import ai.longitudinal as lon
    monkeypatch.setattr(lon, "compare_scans", lambda *a: calls.append(a) or {"n": len(calls)})
    ai_view._compare_cached.clear()
    a = ai_view._compare_cached("p.nii.gz", "c.nii.gz", (1, 1), "20231210", "20261210")
    b = ai_view._compare_cached("p.nii.gz", "c.nii.gz", (1, 1), "20231210", "20261210")
    c = ai_view._compare_cached("p.nii.gz", "c.nii.gz", (1, 2), "20231210", "20261210")  # 다시 분석됨
    assert a == b and len(calls) == 2 and c["n"] == 2
