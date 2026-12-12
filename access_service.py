"""Study-scoped access policy shared by native viewer and processing history."""
from workflow_service import workflow_of


def can_read_study(study, user):
    if not isinstance(study, dict) or not user.get('uid'):
        return False
    role = user.get('role')
    return role in ('registrar', 'manager') or (
        role == 'reviewer' and workflow_of(study)['assignee_uid'] == user['uid'])


def can_save_processing(study, user):
    if not can_read_study(study, user):
        return False
    w = workflow_of(study)
    if user['role'] == 'manager':
        return w['status'] in ('received', 'qc_complete', 'assigned', 'reading', 'submitted', 'completed')
    return (user['role'] == 'reviewer' and w['status'] == 'reading'
            and w['lock_owner'] == user['uid'])


def scoped_catalog(patients, studies, series, user):
    allowed = {s['study_uid']: s for s in studies if s.get('study_uid')
               and can_read_study(s, user)}
    rows = [s for s in series if s.get('study_uid') in allowed
            and s.get('patient_id') == allowed[s['study_uid']].get('patient_id')]
    ids = {s.get('patient_id') for s in allowed.values() if s.get('patient_id')}
    return ([p for p in patients if p.get('patient_id', p.get('_id')) in ids],
            list(allowed.values()), rows)


def registered_series(db, study_uid, series_uid, user, *, write=False, tx=None):
    # Never accept a caller-supplied study or series as authority.
    from pydicom.uid import UID
    for uid in (study_uid, series_uid):
        if not isinstance(uid, str) or not uid or '/' in uid or not UID(uid).is_valid:
            raise ValueError('검사 또는 시리즈 UID가 올바르지 않습니다.')
    def get(name, uid):
        ref = db.collection(name).document(uid)
        snap = ref.get(transaction=tx) if tx is not None else ref.get()
        if not snap.exists:
            raise PermissionError('등록된 검사를 조회할 수 없습니다.')
        return snap.to_dict() or {}
    study = get('studies', study_uid)
    allowed = can_save_processing if write else can_read_study
    if not allowed(study, user):
        raise PermissionError('현재 검사 배정 또는 상태에서 허용되지 않습니다.')
    series = get('series', series_uid)
    if (series.get('study_uid') != study_uid or series.get('series_uid') != series_uid
            or series.get('patient_id') != study.get('patient_id')):
        raise PermissionError('검사와 시리즈 등록 정보가 일치하지 않습니다.')
    return study, series
