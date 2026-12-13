"""Read-only, study-scoped review history for educational PACS."""
from datetime import datetime, timedelta, timezone
from workflow_service import workflow_of, ai_visible

KST = timezone(timedelta(hours=9))


def require_history_role(user):
    if not user.get('uid') or user.get('role') not in ('reviewer', 'manager'):
        raise PermissionError('검토 이력 조회 권한이 없습니다.')


def can_read_history(study, user):
    if not user.get('uid') or not isinstance(study, dict):
        return False
    return user.get('role') == 'manager' or (
        user.get('role') == 'reviewer' and
        workflow_of(study)['assignee_uid'] == user['uid'])


def format_kst(value):
    if not isinstance(value, datetime):
        return '미기록'
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(KST).strftime('%Y-%m-%d %H:%M:%S KST')


def _time(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()
    return 0


def _db(db):
    if db is None:
        from firebase_service import get_db
        return get_db()
    return db


def _query(collection, field, value):
    from google.cloud.firestore_v1.base_query import FieldFilter
    return collection.where(filter=FieldFilter(field, '==', value))


def filter_studies(studies, user, search='', status='all'):
    require_history_role(user)
    q = str(search or '').strip().casefold()
    rows = []
    for uid, study in studies.items():
        if not can_read_history(study, user):
            continue
        w = workflow_of(study)
        if status != 'all' and w['status'] != status:
            continue
        if q not in f"{uid} {study.get('patient_id', '')}".casefold():
            continue
        rows.append({'study_uid': uid, 'patient_id': study.get('patient_id', ''),
                     'study_date': study.get('study_date', ''), 'status': w['status'],
                     'assignee_uid': w['assignee_uid'], 'updated_at': w.get('updated_at')})
    return sorted(rows, key=lambda x: (_time(x['updated_at']), str(x['study_date']), x['study_uid']), reverse=True)


def list_studies(user, search='', status='all', db=None):
    require_history_role(user)
    collection = _db(db).collection('studies')
    if user['role'] == 'reviewer':
        collection = _query(collection, 'workflow.assignee_uid', user['uid'])
    studies = {d.id: d.to_dict() or {} for d in collection.stream()}
    return filter_studies(studies, user, search, status)


def _authorized_study(db, uid, user):
    if not isinstance(uid, str) or not uid or '/' in uid:
        raise ValueError('검사 UID가 올바르지 않습니다.')
    snap = db.collection('studies').document(uid).get()
    if not snap.exists:
        raise PermissionError('검사를 조회할 수 없습니다.')
    study = snap.to_dict() or {}
    if not can_read_history(study, user):
        raise PermissionError('검토 이력 조회 권한이 없습니다.')
    return study


def _rows(db, collection, uid):
    docs = _query(db.collection(collection), 'study_uid', uid).stream()
    rows = []
    for doc in docs:
        value = doc.to_dict() or {}
        if value.get('study_uid') == uid:
            rows.append({**value, 'id': doc.id})
    return rows


def load_history(study_uid, user, db=None):
    require_history_role(user)
    db = _db(db)
    study = _authorized_study(db, study_uid, user)
    w = workflow_of(study)
    events = _rows(db, 'history', study_uid)
    events.sort(key=lambda e: e.get('revision', 0), reverse=True)
    processing = _rows(db, 'processing', study_uid)
    processing.sort(key=lambda e: _time(e.get('created_at')), reverse=True)
    # Only execution metadata, not numerical results or file paths. The AI view
    # remains responsible for validating image digests and showing fresh results.
    visible = ai_visible(study, user)
    ai_records = []
    readings = []
    if visible:
        for row in _rows(db, 'ai_results', study_uid):
            record = {k: row.get(k) for k in ('id', 'series_uid', 'status', 'model', 'created_at', 'updated_at', 'run_by_uid', 'inference_time_sec', 'file_count')}
            settings = row.get('synthseg_settings') or {}
            record['synthseg_settings'] = {k: settings[k] for k in ('crop', 'fast', 'threads') if k in settings} if isinstance(settings, dict) else {}
            ai_records.append(record)
        for row in _rows(db, 'ai_readings', study_uid):
            readings.append({k: row.get(k) for k in ('series_uid', 'reviewer_uid', 'reviewer_email', 'updated_at')})
    # Re-check the live assignment and revision before returning details.
    latest = _authorized_study(db, study_uid, user)
    current = workflow_of(latest)
    if current['revision'] != w['revision'] or current['assignee_uid'] != w['assignee_uid']:
        raise ValueError('검사 상태가 변경되었습니다. 다시 조회하세요.')
    visible = visible and ai_visible(latest, user)
    return {'study_uid': study_uid, 'patient_id': latest.get('patient_id', ''),
            'status': current['status'], 'events': events, 'processing': processing,
            'ai_visible': visible, 'ai_records': ai_records if visible else [],
            'readings': readings if visible else []}
