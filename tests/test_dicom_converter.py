import subprocess
from pathlib import Path

import pytest

from ai import dicom_converter
from ai.dicom_converter import DicomConversionError, convert_series
from ai.inference import analyze_dicom


@pytest.fixture
def series_dir(tmp_path):
    d = tmp_path / "1.2.3.4"
    d.mkdir()
    (d / "a.dcm").write_bytes(b"x")
    return d


@pytest.fixture
def fake_dcm2niix(monkeypatch, tmp_path):
    """dcm2niix 대신 -o 폴더에 지정한 이름의 파일을 만드는 가짜 실행."""
    exe = tmp_path / "dcm2niix"
    exe.write_text("")
    monkeypatch.setenv("DCM2NIIX", str(exe))
    calls = {}

    def install(outputs, returncode=0):
        def run(cmd, **kwargs):
            calls["cmd"] = cmd
            out = Path(cmd[cmd.index("-o") + 1])
            for name in outputs:
                (out / name).write_bytes(b"nii")
            return subprocess.CompletedProcess(cmd, returncode, "", "err line")
        monkeypatch.setattr(dicom_converter.subprocess, "run", run)
        return calls
    return install


def test_converts_single_output_and_keeps_json(series_dir, tmp_path, fake_dcm2niix):
    calls = fake_dcm2niix(["1.2.3.4.nii.gz", "1.2.3.4.json"])
    out = convert_series(series_dir, tmp_path / "out")
    assert out == (tmp_path / "out" / "1.2.3.4.nii.gz").resolve()
    assert out.exists() and out.with_name("1.2.3.4.json").exists()
    cmd = calls["cmd"]
    assert cmd[cmd.index("-z") + 1] == "y" and cmd[cmd.index("-d") + 1] == "0"
    assert cmd[-1] == str(series_dir.resolve())
    # 임시 폴더는 남지 않는다
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["1.2.3.4.json", "1.2.3.4.nii.gz"]


def test_multiple_outputs_rejected(series_dir, tmp_path, fake_dcm2niix):
    fake_dcm2niix(["s_e1.nii.gz", "s_e2.nii.gz"])
    with pytest.raises(DicomConversionError, match="2개"):
        convert_series(series_dir, tmp_path / "out")


def test_failed_run_reports_stderr(series_dir, tmp_path, fake_dcm2niix):
    fake_dcm2niix([], returncode=1)
    with pytest.raises(DicomConversionError, match="err line"):
        convert_series(series_dir, tmp_path / "out")


def test_missing_or_empty_folder(tmp_path):
    with pytest.raises(DicomConversionError):
        convert_series(tmp_path / "nope", tmp_path / "out")
    (tmp_path / "empty").mkdir()
    with pytest.raises(DicomConversionError):
        convert_series(tmp_path / "empty", tmp_path / "out")


def test_dcm2niix_not_found(series_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("DCM2NIIX", str(tmp_path / "missing"))
    with pytest.raises(DicomConversionError, match="dcm2niix"):
        convert_series(series_dir, tmp_path / "out")


def test_analyze_dicom_returns_error_dict(tmp_path):
    result = analyze_dicom(tmp_path / "nope", tmp_path / "results")
    assert result["status"] == "error" and "DICOM" in result["message"]
