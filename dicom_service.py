"""NeuroScope v0.3: local MRI DICOM registration (one series at a time)."""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from threading import Lock
import logging
import os
import uuid

import pandas as pd
import pydicom
import streamlit as st
from pydicom.uid import UID
from firebase_admin import firestore
from firebase_service import get_db, require_role
from source_identity import resolve_source

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 250 * 1024 * 1024
MAX_FILES = 1000

def registered_sources(db):

    sources = set()

    for doc in db.collection("studies").stream():

        data = doc.to_dict() or {}

        source = data.get("source")

        if isinstance(source, str) and source.strip():
            sources.add(source)

    return sources

@st.cache_resource
def storage_lock():
    return Lock()


def read_uid(ds, field):
    value = str(ds.get(field, "")).strip()
    if not value or not UID(value).is_valid:
        raise ValueError(f"올바른 {field} 값이 없습니다.")
    return value


def inspect_files(files, source, known_sources=()):

    source = resolve_source(
        source,
        known_sources
    )

    if not files or len(files) > MAX_FILES:
        raise ValueError("한 번에 1~1,000개 파일을 선택하세요.")
    if sum(f.size for f in files) > MAX_BYTES:
        raise ValueError("한 번에 최대 250MB까지 등록할 수 있습니다.")

    records = {}
    series_info = None
    study_info = None
    patient_info = None

    for f in files:
        raw = f.getvalue()
        try:
            ds = pydicom.dcmread(BytesIO(raw), force=False)
        except (pydicom.errors.InvalidDicomError, OSError, ValueError):
            raise ValueError("DICOM이 아닌 파일이 포함되어 있습니다.") from None

        if str(ds.get("Modality", "")) != "MR":
            raise ValueError("MR(MRI) 영상만 등록할 수 있습니다.")
        if "PixelData" not in ds or not ds.PixelData:
            raise ValueError("영상 픽셀 데이터가 없는 DICOM입니다.")
        if int(ds.get("NumberOfFrames", 1)) != 1:
            raise ValueError("이번 버전은 파일당 한 단면인 MRI만 지원합니다.")

        study_uid = read_uid(ds, "StudyInstanceUID")
        series_uid = read_uid(ds, "SeriesInstanceUID")
        sop_uid = read_uid(ds, "SOPInstanceUID")
        raw_patient_id = str(ds.get("PatientID", "")).strip()
        issuer = str(ds.get("IssuerOfPatientID", "")).strip()
        # Store a pseudonymous study-workspace identifier, not PatientName.
        identity = "\0".join([source, issuer, raw_patient_id or study_uid])
        patient_id = "MRI-" + sha256(identity.encode()).hexdigest()[:24]
        rows = int(ds.get("Rows", 0))
        cols = int(ds.get("Columns", 0))
        if rows <= 0 or cols <= 0:
            raise ValueError("영상 해상도 정보가 올바르지 않습니다.")
        spacing = [float(x) for x in ds.get("PixelSpacing", [])]
        current = (patient_id, study_uid, series_uid, rows, cols)
        if series_info is None:
            series_info = current
            study_info = {
                "study_uid": study_uid,
                "patient_id": patient_id,
                "modality": "MR",
                "study_date": str(ds.get("StudyDate", "")),
                "source": source,
            }
            patient_info = {"patient_id": patient_id, "source": source}
            pixel_spacing = spacing
        elif current != series_info:
            raise ValueError("서로 다른 환자·검사·시리즈 또는 해상도의 파일이 섞여 있습니다.")
        elif spacing != pixel_spacing:
            raise ValueError("픽셀 간격이 다른 영상이 섞여 있습니다.")

        if sop_uid in records and records[sop_uid] != raw:
            raise ValueError("동일한 SOP UID에 서로 다른 영상이 있습니다.")
        records[sop_uid] = raw

    patient_id, study_uid, series_uid, rows, cols = series_info
    series = {
        "series_uid": series_uid,
        "study_uid": study_uid,
        "patient_id": patient_id,
        "modality": "MR",
        "rows": rows,
        "columns": cols,
        "pixel_spacing_mm": pixel_spacing,
        "storage_path": f"data/dicom/{study_uid}/{series_uid}",
        "source": source,
    }
    return patient_info, study_info, series, records


def save_series(patient, study, series, records, user):
    require_role(user, "registrar")
    from workflow_service import series_addition, workflow_of, WorkflowError

    db = get_db()
    dest = ROOT / series["storage_path"]
    patient_ref = db.collection("patients").document(patient["patient_id"])
    study_ref = db.collection("studies").document(study["study_uid"])
    series_ref = db.collection("series").document(series["series_uid"])

    def validate(study_snap, series_snap):
        for snap, expected in (
            (study_snap, {"patient_id": study["patient_id"], "source": study["source"]}),
            (series_snap, {k: series[k] for k in ("study_uid", "patient_id", "source", "rows", "columns", "pixel_spacing_mm")}),
        ):
            if snap.exists and any((snap.to_dict() or {}).get(k) != v for k, v in expected.items()):
                raise ValueError("기존 UID의 검사 정보와 일치하지 않습니다.")

    # Same lock as apply_transition: one writable Streamlit process on one VM.
    with storage_lock():
        if resolve_source(series["source"], registered_sources(db)) != series["source"]:
            raise ValueError("등록된 출처 정보가 변경되었습니다. 영상을 다시 확인하고 등록하세요.")
        initial_study = study_ref.get()
        initial_series = series_ref.get()
        validate(initial_study, initial_series)
        initial_data = initial_study.to_dict() or {} if initial_study.exists else {}
        initial_revision = workflow_of(initial_data)['revision']
        new_files = []
        for uid, raw in records.items():
            path = dest / f"{uid}.dcm"
            if path.exists():
                if path.read_bytes() != raw:
                    raise ValueError("동일한 SOP UID의 기존 영상과 내용이 다릅니다.")
            else:
                new_files.append((path, raw))
        existing_count = sum(1 for p in dest.glob("*.dcm") if p.is_file())
        count = existing_count + len(new_files)
        old_count = (initial_series.to_dict() or {}).get('file_count') if initial_series.exists else None
        # Exact duplicate in a registered series is a no-op, even after completion.
        if initial_study.exists and initial_series.exists and not new_files and old_count == count:
            return 0, count
        series_addition(initial_data, user)  # deny before touching disk
        created = []
        try:
            dest.mkdir(parents=True, exist_ok=True)
            for path, raw in new_files:
                tmp = dest / f".{uuid.uuid4().hex}.tmp"
                try:
                    tmp.write_bytes(raw)
                    os.replace(tmp, path)
                    created.append(path)
                finally:
                    tmp.unlink(missing_ok=True)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise

        @firestore.transactional
        def commit(tx):
            # Transaction callbacks only touch Firestore, not local files.
            current_study = study_ref.get(transaction=tx)
            current_series = series_ref.get(transaction=tx)
            validate(current_study, current_series)
            data = (current_study.to_dict() or {}) if current_study.exists else {}
            if workflow_of(data)['revision'] != initial_revision:
                raise WorkflowError('검사 상태가 변경되었습니다. 다시 조회한 후 등록하세요.')
            w, event = series_addition(data, user)
            audit = {"updated_at": firestore.SERVER_TIMESTAMP, "updated_by": user["uid"]}
            study_payload = {**study, **audit}
            if event:
                w['updated_at'] = firestore.SERVER_TIMESTAMP
                study_payload['workflow'] = w
                event.update(study_uid=study['study_uid'], series_uid=series['series_uid'],
                             created_at=firestore.SERVER_TIMESTAMP)
                event_ref = db.collection('history').document(f"{study['study_uid']}_{w['revision']}")
                tx.create(event_ref, event)
            tx.set(patient_ref, {**patient, **audit}, merge=True)
            tx.set(study_ref, study_payload, merge=True)
            tx.set(series_ref, {**series, 'file_count': count, **audit}, merge=True)

        try:
            commit(db.transaction())
        except (ValueError, PermissionError):
            # A known precondition failure did not commit this transaction.
            for path in created:
                path.unlink(missing_ok=True)
            raise
        except Exception:
            # An unknown network failure can have an ambiguous commit outcome.
            # Preserve original and new files; retry/reconcile before continuing.
            logging.getLogger(__name__).exception('Registration transaction outcome uncertain; reconcile files and Firestore')
            raise
        return len(new_files), count


def show_upload(user):

    """MRI 영상 등록 페이지"""

    try:
        require_role(user, "registrar")

    except PermissionError as exc:
        st.error(str(exc))
        return

    st.caption("NEUROSCOPE / UPLOAD")
    st.title("영상 등록")
    st.write("공개 연구용 뇌 MRI DICOM 파일을 등록합니다.")
    st.info("한 번에 동일한 MRI 시리즈를 선택하세요. ZIP은 먼저 압축을 풀어 주세요.")

    source = st.text_input("데이터 출처", placeholder="예: 공개 데이터셋 DOI 또는 공식 URL").strip()
    confirmed = st.checkbox("사용 허가와 비식별 처리를 확인한 교육용 데이터입니다.")
    files = st.file_uploader("DICOM 파일 선택", accept_multiple_files=True, key="mri_upload")
    if not files:
        return
    if not source or not confirmed:
        st.warning("데이터 출처를 입력하고 이용 조건 및 비식별 여부를 확인하세요.")
        return
    if len(source) > 300:
        st.warning("데이터 출처는 300자 이내로 입력하세요.")
        return

    try:

        known_sources = registered_sources(
            get_db()
        )

        patient, study, series, records = inspect_files(
            files,
            source,
            known_sources
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"DICOM 읽기 실패: {type(exc).__name__}")
        return

    a, b, c = st.columns(3)
    a.metric("선택 영상", len(records))
    b.metric("촬영 종류", "MR")
    c.metric("영상 해상도", f'{series["rows"]} × {series["columns"]}')
    st.dataframe(pd.DataFrame([
        {"항목": "환자 코드", "값": patient["patient_id"]},
        {"항목": "검사 UID", "값": study["study_uid"]},
        {"항목": "시리즈 UID", "값": series["series_uid"]},
        {"항목": "픽셀 간격 (mm)", "값": str(series["pixel_spacing_mm"])},
        {"항목": "데이터 출처", "값": source},
    ]), hide_index=True, use_container_width=True)

    if st.button("검사 정보 및 영상 저장", type="primary", use_container_width=True):
        try:
            with st.spinner("DICOM 원본 및 검사 정보를 저장하는 중..."):
                added, count = save_series(patient, study, series, records, user)
            st.success(f"등록 완료: 신규 {added}개 / 저장된 시리즈 영상 총 {count}개")
            st.caption("동일한 SOP UID와 파일 내용은 중복 등록하지 않습니다.")
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            logging.getLogger(__name__).warning("DICOM registration failed: %s", type(exc).__name__)
            st.error(f"저장 실패: {type(exc).__name__}. 설정을 확인한 뒤 같은 파일로 다시 시도하세요.")
