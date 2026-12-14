"""SynthSeg 실행 없이 확인할 수 있는 부피 파싱·입력 검사 테스트."""
import pytest

from ai.inference import analyze_mri
from ai.segmentation import SynthSegError, read_volumes_csv, run_synthseg


def test_read_volumes_csv_converts_mm3_to_ml(tmp_path):
    csv_path = tmp_path / "vol.csv"
    csv_path.write_text(
        "subject,left hippocampus,right hippocampus,left lateral ventricle\n"
        "s1,4290.5,4590.0,10520.0\n"
    )
    v = read_volumes_csv(csv_path)
    assert v["hippocampus_left"] == pytest.approx(4.2905, abs=1e-3)  # 소수점 3자리 반올림
    assert v["hippocampus_right"] == pytest.approx(4.59)
    assert v["ventricle_left"] == pytest.approx(10.52)
    assert v["all_labels_total"] == pytest.approx(19.4005, abs=1e-3)
    assert "thalamus_left" not in v  # CSV에 없는 구조는 넣지 않는다


def test_read_volumes_csv_rejects_empty(tmp_path):
    csv_path = tmp_path / "vol.csv"
    csv_path.write_text("subject,left hippocampus\n")
    with pytest.raises(SynthSegError):
        read_volumes_csv(csv_path)


def test_run_synthseg_rejects_missing_file(tmp_path):
    with pytest.raises(SynthSegError, match="입력 파일이 없습니다"):
        run_synthseg(tmp_path / "none.nii.gz", tmp_path)


def test_run_synthseg_rejects_non_nifti(tmp_path):
    png = tmp_path / "slice.png"
    png.write_bytes(b"\x89PNG")
    with pytest.raises(SynthSegError, match="NIfTI"):
        run_synthseg(png, tmp_path)


def test_run_synthseg_requires_env(tmp_path, monkeypatch):
    nii = tmp_path / "t1.nii.gz"
    nii.write_bytes(b"")
    monkeypatch.delenv("SYNTHSEG_DIR", raising=False)
    with pytest.raises(SynthSegError, match="SYNTHSEG_DIR"):
        run_synthseg(nii, tmp_path)


def test_analyze_mri_returns_error_dict_instead_of_raising(tmp_path):
    result = analyze_mri(tmp_path / "none.nii.gz", tmp_path)
    assert result["status"] == "error"
    assert "입력 파일이 없습니다" in result["message"]


def test_run_synthseg_passes_absolute_paths(tmp_path, monkeypatch):
    """SynthSeg은 SYNTHSEG_DIR에서 실행되므로 상대 경로가 그대로 넘어가면 안 된다."""
    import subprocess

    synthseg_dir = tmp_path / "SynthSeg"
    synthseg_dir.mkdir()
    fake_python = tmp_path / "python"
    fake_python.write_text("")
    work = tmp_path / "work"
    work.mkdir()
    (work / "t1.nii.gz").write_bytes(b"")
    monkeypatch.chdir(work)
    monkeypatch.setenv("SYNTHSEG_DIR", str(synthseg_dir))
    monkeypatch.setenv("SYNTHSEG_PYTHON", str(fake_python))

    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 1, "", "fail")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SynthSegError):
        run_synthseg("t1.nii.gz", "out")
    cmd = seen["cmd"]
    assert cmd[cmd.index("--i") + 1] == str(work / "t1.nii.gz")
    assert cmd[cmd.index("--o") + 1].startswith(str(work / "out"))


def _capture_cmd(tmp_path, monkeypatch):
    import subprocess

    synthseg_dir = tmp_path / "SynthSeg"
    synthseg_dir.mkdir()
    fake_python = tmp_path / "python"
    fake_python.write_text("")
    (tmp_path / "t1.nii.gz").write_bytes(b"")
    monkeypatch.setenv("SYNTHSEG_DIR", str(synthseg_dir))
    monkeypatch.setenv("SYNTHSEG_PYTHON", str(fake_python))
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 1, "", "fail")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SynthSegError):
        run_synthseg(tmp_path / "t1.nii.gz", tmp_path / "out")
    return seen["cmd"]


def test_low_memory_settings_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNTHSEG_CROP", raising=False)
    monkeypatch.delenv("SYNTHSEG_FAST", raising=False)
    cmd = _capture_cmd(tmp_path, monkeypatch)
    assert cmd[cmd.index("--crop") + 1] == "160" and "--fast" in cmd


def test_full_settings_by_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTHSEG_CROP", "0")
    monkeypatch.setenv("SYNTHSEG_FAST", "0")
    cmd = _capture_cmd(tmp_path, monkeypatch)
    assert "--crop" not in cmd and "--fast" not in cmd


@pytest.mark.parametrize("value", ["abc", "100", "64", "300"])
def test_bad_crop_rejected(tmp_path, monkeypatch, value):
    monkeypatch.setenv("SYNTHSEG_CROP", value)
    monkeypatch.setenv("SYNTHSEG_DIR", str(tmp_path))
    monkeypatch.setenv("SYNTHSEG_PYTHON", str(tmp_path))
    (tmp_path / "t1.nii.gz").write_bytes(b"")
    with pytest.raises(SynthSegError, match="SYNTHSEG_CROP"):
        run_synthseg(tmp_path / "t1.nii.gz", tmp_path / "out")


@pytest.mark.parametrize("value,fast", [("1", True), ("TRUE", True), ("on", True), ("0", False), ("false", False), ("No", False)])
def test_fast_flag_values(tmp_path, monkeypatch, value, fast):
    monkeypatch.delenv("SYNTHSEG_CROP", raising=False)
    monkeypatch.setenv("SYNTHSEG_FAST", value)
    assert ("--fast" in _capture_cmd(tmp_path, monkeypatch)) is fast


@pytest.mark.parametrize("value", ["abc", "2", "", "fast"])
def test_bad_fast_rejected(tmp_path, monkeypatch, value):
    monkeypatch.delenv("SYNTHSEG_CROP", raising=False)
    monkeypatch.setenv("SYNTHSEG_FAST", value)
    monkeypatch.setenv("SYNTHSEG_DIR", str(tmp_path))
    monkeypatch.setenv("SYNTHSEG_PYTHON", str(tmp_path))
    (tmp_path / "t1.nii.gz").write_bytes(b"")
    with pytest.raises(SynthSegError, match="SYNTHSEG_FAST"):
        run_synthseg(tmp_path / "t1.nii.gz", tmp_path / "out")


def test_threads_default_4(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNTHSEG_THREADS", raising=False)
    cmd = _capture_cmd(tmp_path, monkeypatch)
    assert cmd[cmd.index("--threads") + 1] == "4"


def test_threads_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTHSEG_THREADS", " 1 ")
    cmd = _capture_cmd(tmp_path, monkeypatch)
    assert cmd[cmd.index("--threads") + 1] == "1"


def test_threads_argument_overrides_env(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("SYNTHSEG_THREADS", "1")
    (tmp_path / "SynthSeg").mkdir()
    (tmp_path / "python").write_text("")
    (tmp_path / "t1.nii.gz").write_bytes(b"")
    monkeypatch.setenv("SYNTHSEG_DIR", str(tmp_path / "SynthSeg"))
    monkeypatch.setenv("SYNTHSEG_PYTHON", str(tmp_path / "python"))
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 1, "", "fail")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SynthSegError):
        run_synthseg(tmp_path / "t1.nii.gz", tmp_path / "out", threads=2)
    assert seen["cmd"][seen["cmd"].index("--threads") + 1] == "2"


@pytest.mark.parametrize("value", ["abc", "0", "17", "-1", "1.5", ""])
def test_bad_threads_env_rejected(tmp_path, monkeypatch, value):
    monkeypatch.setenv("SYNTHSEG_THREADS", value)
    monkeypatch.setenv("SYNTHSEG_DIR", str(tmp_path))
    monkeypatch.setenv("SYNTHSEG_PYTHON", str(tmp_path))
    (tmp_path / "t1.nii.gz").write_bytes(b"")
    with pytest.raises(SynthSegError, match="SYNTHSEG_THREADS"):
        run_synthseg(tmp_path / "t1.nii.gz", tmp_path / "out")


@pytest.mark.parametrize("value", [0, 17, True, 2.0])
def test_bad_threads_argument_rejected(tmp_path, monkeypatch, value):
    monkeypatch.delenv("SYNTHSEG_THREADS", raising=False)
    monkeypatch.setenv("SYNTHSEG_DIR", str(tmp_path))
    monkeypatch.setenv("SYNTHSEG_PYTHON", str(tmp_path))
    (tmp_path / "t1.nii.gz").write_bytes(b"")
    with pytest.raises(SynthSegError, match="threads"):
        run_synthseg(tmp_path / "t1.nii.gz", tmp_path / "out", threads=value)
