import pytest

from types import SimpleNamespace
from pydicom.dataset import Dataset

from source_identity import (
    source_key,
    resolve_source
)

from dicom_service import (
    inspect_files,
    save_series
)


def test_source_case_normalization():

    a = "Zenodo 7213153"
    b = "zenodo 7213153"

    assert source_key(a) == source_key(b)


def test_source_whitespace():

    a = "Zenodo   7213153"
    b = "zenodo 7213153"

    assert source_key(a) == source_key(b)


def test_source_doi_normalization():

    a = "Zenodo 10.5281/zenodo.7213153"

    b = (
        "https://doi.org/"
        "10.5281/zenodo.7213153"
    )

    assert source_key(a) == source_key(b)


def test_different_sources():

    a = "Zenodo 7213153"
    b = "Zenodo 1234567"

    assert source_key(a) != source_key(b)


def test_legacy_source_preserved():

    original = "Zenodo 10.5281/zenodo.7213153"

    result = resolve_source(
        "zenodo 7213153",
        [original]
    )

    assert result == original


@pytest.mark.parametrize(
    "role",
    ["reviewer", "manager"]
)
def test_non_registrar_cannot_save_series(role):

    user = {
        "uid": "test_user",
        "role": role
    }

    with pytest.raises(PermissionError):

        save_series(
            {},
            {},
            {},
            {},
            user
        )


def test_same_patient_different_series(monkeypatch):

    source = "Zenodo 10.5281/zenodo.7213153"

    def fake_dicom(series_uid):

        ds = Dataset()

        ds.Modality = "MR"
        ds.PatientID = "TEST-001"

        ds.StudyInstanceUID = "1.2.3"

        ds.SeriesInstanceUID = series_uid

        ds.SOPInstanceUID = series_uid + ".1"

        ds.Rows = 1
        ds.Columns = 1

        ds.PixelSpacing = [1.0, 1.0]

        ds.PixelData = b"\x00\x00"

        return ds

    files = [
        SimpleNamespace(
            size=2,
            getvalue=lambda: b"\x00\x00"
        )
    ]

    monkeypatch.setattr(
        "dicom_service.pydicom.dcmread",
        lambda *args, **kwargs: fake_dicom(
            "1.2.3.4"
        )
    )

    patient_a, study_a, series_a, _ = inspect_files(
        files,
        source,
        [source]
    )

    monkeypatch.setattr(
        "dicom_service.pydicom.dcmread",
        lambda *args, **kwargs: fake_dicom(
            "1.2.3.5"
        )
    )

    patient_b, study_b, series_b, _ = inspect_files(
        files,
        "zenodo 7213153",
        [source]
    )

    assert patient_a["patient_id"] == patient_b["patient_id"]

    assert study_a["study_uid"] == study_b["study_uid"]

    assert series_a["series_uid"] != series_b["series_uid"]


@pytest.mark.parametrize(
    "role, allowed",
    [
        ("registrar", True),
        ("reviewer", False),
        ("manager", False)
    ]
)
def test_upload_page_permission(
    monkeypatch,
    role,
    allowed
):
    import dicom_service

    titles = []
    errors = []

    fake_st = SimpleNamespace(
        caption=lambda *a, **k: None,
        title=lambda value: titles.append(value),
        write=lambda *a, **k: None,
        info=lambda *a, **k: None,
        text_input=lambda *a, **k: "",
        checkbox=lambda *a, **k: False,
        file_uploader=lambda *a, **k: [],
        error=lambda value: errors.append(value)
    )

    monkeypatch.setattr(
        dicom_service,
        "st",
        fake_st
    )

    user = {
        "uid": "test_user",
        "role": role
    }

    dicom_service.show_upload(user)

    if allowed:
        assert "영상 등록" in titles
        assert not errors
    else:
        assert not titles
        assert errors