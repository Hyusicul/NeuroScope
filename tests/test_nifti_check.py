import gzip

import nibabel as nib
import numpy as np
import pytest

from ai import inference
from ai.nifti_check import NiftiCheckError, axis_tilt_deg, check_nifti, obliquity_deg


def _vol(shape=(40, 40, 40)):
    rng = np.random.default_rng(0)
    return rng.normal(100, 10, shape).astype(np.float32)


def _save(path, data, affine=np.eye(4)):
    nib.save(nib.Nifti1Image(data, affine), str(path))
    return path


def _rot_x(deg):
    """R축을 중심으로 deg도 기운 1mm affine (앞뒤·위아래 축이 섞임)."""
    t = np.radians(deg)
    a = np.eye(4)
    a[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    return a


def test_valid_volume(tmp_path):
    info = check_nifti(_save(tmp_path / "ok.nii.gz", _vol(), np.diag([1, 1, 1.2, 1])))
    assert info["shape"] == [40, 40, 40] and info["voxel_mm"] == [1.0, 1.0, 1.2]
    assert info["axcodes"] == "RAS" and info["obliquity_deg"] == 0.0


def test_truncated_gzip_rejected(tmp_path):
    good = _save(tmp_path / "good.nii.gz", _vol())
    raw = good.read_bytes()
    bad = tmp_path / "bad.nii.gz"
    bad.write_bytes(raw[: len(raw) // 2])          # 전송 중 잘린 파일
    with pytest.raises(NiftiCheckError, match="읽을 수 없습니다"):
        check_nifti(bad)


def test_not_a_nifti_rejected(tmp_path):
    fake = tmp_path / "fake.nii.gz"
    fake.write_bytes(gzip.compress(b"this is not a nifti header" * 20))
    with pytest.raises(NiftiCheckError, match="읽을 수 없습니다"):
        check_nifti(fake)


def _save_raw_sform(path, srows):
    """헤더의 sform 행을 직접 써서 nibabel이 만들지 못하는 '손상된 헤더'를 흉내 낸다 (.nii, 압축 없음)."""
    import struct

    nib.save(nib.Nifti1Image(_vol(), np.eye(4)), str(path))
    raw = bytearray(path.read_bytes())
    struct.pack_into("<hh", raw, 252, 0, 1)                    # qform_code=0, sform_code=1 → sform 사용
    for i, row in enumerate(srows):                            # srow_x/y/z: 280, 296, 312
        struct.pack_into("<4f", raw, 280 + 16 * i, *row)
    path.write_bytes(bytes(raw))
    return path


@pytest.mark.parametrize("srows, msg", [
    ([(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0)], "affine"),          # 위아래 축 크기 0
    ([(1, 1, 0, 0), (1, 1, 0, 0), (0, 0, 1, 0)], "affine"),          # 두 축이 겹침
    ([(1000, 0, 0, 0), (0, 1000, 0, 0), (0, 0, 1000, 0)], "복셀 간격"),  # m 단위로 잘못 저장
])
def test_bad_affine_rejected(tmp_path, srows, msg):
    with pytest.raises(NiftiCheckError, match=msg):
        check_nifti(_save_raw_sform(tmp_path / "a.nii", srows))


def test_nan_affine_rejected(tmp_path):
    # nibabel은 저장할 때 NaN affine을 막으므로, 읽은 뒤의 affine을 바꿔 검사 경로를 확인한다
    p = _save(tmp_path / "a.nii.gz", _vol())
    orig = nib.load

    class _Img:
        def __init__(self, img):
            self.dataobj, self.affine = img.dataobj, np.full((4, 4), np.nan)
    import ai.nifti_check as nc
    nc.nib.load = lambda f: _Img(orig(f))
    try:
        with pytest.raises(NiftiCheckError, match="NaN"):
            check_nifti(p)
    finally:
        nc.nib.load = orig


@pytest.mark.parametrize("data, msg", [
    (np.zeros((40, 40, 40), np.float32), "같은 값"),
    (_vol((40, 40, 3)), "얇습니다"),
    (_vol((40, 40, 40, 2)), "3차원"),
])
def test_bad_data_rejected(tmp_path, data, msg):
    with pytest.raises(NiftiCheckError, match=msg):
        check_nifti(_save(tmp_path / "d.nii.gz", data))


def test_nan_voxels_rejected(tmp_path):
    v = _vol()
    v[5, 5, 5] = np.nan
    with pytest.raises(NiftiCheckError, match="NaN"):
        check_nifti(_save(tmp_path / "n.nii.gz", v))


def test_obliquity_measures():
    assert obliquity_deg(_rot_x(20)) == pytest.approx(20)
    assert axis_tilt_deg(_rot_x(20), 1, 1) == pytest.approx(20)   # 앞뒤 축이 20도 기움
    assert axis_tilt_deg(_rot_x(20), 0, 0) == pytest.approx(0)    # 좌우 축은 그대로


# --- analyze_mri는 어떤 입력에도 예외를 던지지 않는다 -------------------------------

def test_analyze_mri_reports_corrupt_input_before_synthseg(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(inference, "run_synthseg", lambda *a, **k: called.append(1))
    bad = tmp_path / "bad.nii.gz"
    bad.write_bytes(b"\x1f\x8b broken")
    r = inference.analyze_mri(bad, tmp_path / "out")
    assert r["status"] == "error" and "읽을 수 없습니다" in r["message"]
    assert not called                                   # 1분짜리 분할을 돌리기 전에 걸러짐


def test_analyze_mri_catches_unexpected_errors(tmp_path, monkeypatch):
    good = _save(tmp_path / "ok.nii.gz", _vol())

    def boom(*a, **k):
        raise RuntimeError("TensorFlow 메모리 부족")
    monkeypatch.setattr(inference, "run_synthseg", boom)
    r = inference.analyze_mri(good, tmp_path / "out")
    assert r == {"status": "error",
                 "message": "AI 분석 중 예상하지 못한 오류가 났습니다 (RuntimeError: TensorFlow 메모리 부족)"}


def test_analyze_mri_keeps_volumes_when_mta_and_evans_fail(tmp_path, monkeypatch):
    from types import SimpleNamespace

    good = _save(tmp_path / "ok.nii.gz", _vol())
    seg = _save(tmp_path / "seg.nii.gz", np.zeros((40, 40, 40), np.int16))   # 해마·뇌실 없음
    monkeypatch.setattr(inference, "run_synthseg", lambda *a, **k: SimpleNamespace(
        model="SynthSeg 1.0", segmentation_path=seg, volumes_ml={"hippocampus_left": 4.0},
        inference_time_sec=1.0, settings={"crop": 160, "fast": True, "threads": 4}))

    def singular(*a, **k):
        raise np.linalg.LinAlgError("Singular matrix")
    monkeypatch.setattr(inference, "evans_index", singular)
    r = inference.analyze_mri(good, tmp_path / "out")
    assert r["status"] == "success" and r["volumes_ml"] == {"hippocampus_left": 4.0}
    assert r["mta"]["available"] is False and "해마" in r["mta"]["message"]
    assert r["evans"] == {"available": False, "message": "Singular matrix"}
    assert r["input"]["shape"] == [40, 40, 40]


def test_analyze_dicom_catches_unexpected_errors(tmp_path, monkeypatch):
    def denied(*a, **k):
        raise PermissionError("읽기 권한 없음")
    monkeypatch.setattr(inference, "convert_series", denied)
    r = inference.analyze_dicom(tmp_path, tmp_path / "out")
    assert r["status"] == "error" and "PermissionError" in r["message"]
