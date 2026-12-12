"""Persist and replay native DICOM slice processing, without modifying source pixels."""
from __future__ import annotations
import hashlib
import json
import math
import numpy as np
from access_service import registered_series, can_save_processing
from workflow_service import workflow_of

READ_ROLES = ('registrar', 'reviewer', 'manager')
WRITE_ROLES = ('reviewer', 'manager')


def authorize(user, write=False):
    if not user.get('uid') or user.get('role') not in (WRITE_ROLES if write else READ_ROLES):
        raise PermissionError('영상처리 기록에 대한 권한이 없습니다.')


def pixel_digest(arr):
    a = np.ascontiguousarray(arr, dtype='<f4')
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError('유효한 2D 영상이 아닙니다.')
    return hashlib.sha256(f'{a.shape[0]}x{a.shape[1]}:f32le:'.encode() + a.tobytes()).hexdigest()


def slice_identity(study_uid, series_uid, sop_uid, arr, spacing):
    from pydicom.uid import UID
    ids = [str(v or '') for v in (study_uid, series_uid, sop_uid)]
    if not all(v and UID(v).is_valid for v in ids):
        raise ValueError('DICOM UID가 올바르지 않습니다.')
    try:
        sp = [float(v) for v in spacing]
        if len(sp) != 2 or not all(math.isfinite(v) and v > 0 for v in sp):
            sp = None
    except (TypeError, ValueError):
        sp = None
    return dict(zip(('study_uid', 'series_uid', 'sop_uid'), ids),
                pixel_sha256=pixel_digest(arr), shape=list(np.shape(arr)), pixel_spacing=sp)


def check_identity(saved, current):
    for key in ('study_uid', 'series_uid', 'sop_uid', 'pixel_sha256', 'shape', 'pixel_spacing'):
        if saved.get(key) != current.get(key):
            raise ValueError('저장된 원본 단면과 현재 영상이 일치하지 않습니다: ' + key)


def recompute(arr, spacing, record):
    from ai import image_processing as ip, roi_analysis as ra
    from ai.viewer_panel import processing_record, pixel_area
    if record.get('version') != ip.VERSION:
        raise ValueError('알고리즘 버전이 달라 동일 조건 재현을 보장할 수 없습니다.')
    roi = record.get('roi')
    if not isinstance(roi, dict):
        raise ValueError('현재는 사각형 ROI 기록만 재현할 수 있습니다.')
    roi_mask = ra.rect_mask(np.shape(arr), roi)
    name = record['algorithm']
    # Match the native viewer, which does not pass a SynthSeg label or mask.
    mask = ip.head_mask(arr) if name == 'otsu' else None
    result = ip.apply(arr, name, record['params'], mask=mask)
    comparison = None
    if name not in ('otsu', 'quality'):
        comparison = ra.compare(result['input'], result['output'], roi_mask,
                                pixel_area_mm2=pixel_area(spacing))
    fresh = processing_record(result, roi, comparison)
    if name == 'otsu':
        count = int((np.asarray(result['output']) > 0)[roi_mask].sum())
        fresh['roi_candidate'] = {'pixels': count, 'fraction': count / int(roi_mask.sum())}
    return result, fresh


def build_record(user, identity, arr, panel_record):
    authorize(user, write=True)
    if identity['pixel_sha256'] != pixel_digest(arr):
        raise ValueError('원본 영상이 변경되었습니다.')
    import cv2
    result, rec = recompute(arr, identity['pixel_spacing'], panel_record)
    payload = {**identity, 'schema_version': 1, 'algorithm': rec['algorithm'],
               'record': rec, 'output_sha256': pixel_digest(result['output']),
               'numpy_version': np.__version__, 'opencv_version': cv2.__version__,
               'actor_uid': user['uid'], 'actor_role': user['role'],
               'actor_email': user.get('email') or ''}
    # Reject non-JSON / non-finite statistics instead of silently corrupting records.
    json.dumps(payload, allow_nan=False)
    return payload


def replay_record(user, saved, current, arr):
    authorize(user)
    check_identity(saved, current)
    if current['pixel_sha256'] != pixel_digest(arr):
        raise ValueError('원본 영상이 변경되었습니다.')
    result, fresh = recompute(arr, current['pixel_spacing'], saved['record'])
    return result, fresh, pixel_digest(result['output']) == saved['output_sha256']


def processing_access(user, identity, db=None):
    authorize(user)
    if db is None:
        from firebase_service import get_db
        db = get_db()
    study, _ = registered_series(db, identity['study_uid'], identity['series_uid'], user)
    return can_save_processing(study, user)


def save_record(user, identity, arr, panel_record, db=None):
    authorize(user, write=True)
    from firebase_admin import firestore
    if db is None:
        from firebase_service import get_db
        db = get_db()
    study, _ = registered_series(db, identity['study_uid'], identity['series_uid'], user, write=True)
    revision = workflow_of(study)['revision']
    payload = build_record(user, identity, arr, panel_record)
    payload['created_at'] = firestore.SERVER_TIMESTAMP
    payload['workflow_revision'] = revision
    ref = db.collection('processing').document()

    @firestore.transactional
    def commit(tx):
        current, _ = registered_series(db, identity['study_uid'], identity['series_uid'], user, write=True, tx=tx)
        if workflow_of(current)['revision'] != revision:
            raise ValueError('검사 상태가 변경되었습니다. 다시 조회하세요.')
        tx.set(ref, payload)
    commit(db.transaction())
    return ref.id


def list_records(user, identity, db=None):
    authorize(user)
    from google.cloud.firestore_v1.base_query import FieldFilter
    if db is None:
        from firebase_service import get_db
        db = get_db()
    registered_series(db, identity['study_uid'], identity['series_uid'], user)
    query = db.collection('processing').where(filter=FieldFilter('sop_uid', '==', identity['sop_uid']))
    rows = []
    for doc in query.stream():
        data = doc.to_dict() or {}
        if data.get('study_uid') == identity['study_uid'] and data.get('series_uid') == identity['series_uid']:
            rows.append({**data, 'id': doc.id})
    def time_key(row):
        t = row.get('created_at')
        return t.timestamp() if hasattr(t, 'timestamp') else 0
    registered_series(db, identity['study_uid'], identity['series_uid'], user)
    return sorted(rows, key=time_key, reverse=True)
