"""Educational PACS workflow. All mutations use a Firestore transaction.
Existing studies without workflow metadata are treated as received.
"""
from __future__ import annotations

from copy import deepcopy

STATUS_LABELS = {
    'received': '접수', 'qc_complete': '점검 완료', 'assigned': '배정',
    'reading': '판독 중', 'submitted': '판독 제출', 'completed': '판독 완료',
}
# action: (source, target, role, requires assignment/lock ownership)
RULES = {
    'qc': ('received', 'qc_complete', 'registrar', False),
    'rescan': ('qc_complete', 'received', 'registrar', False),
    'rescan_assigned': ('assigned', 'received', 'reviewer', True),
    'rescan_reading': ('reading', 'received', 'reviewer', True),
    'assign': ('qc_complete', 'assigned', 'manager', False),
    'start': ('assigned', 'reading', 'reviewer', True),
    'submit': ('reading', 'submitted', 'reviewer', True),
    'complete': ('submitted', 'completed', 'manager', False),
    'return': ('submitted', 'assigned', 'manager', False),
    'unlock': ('reading', 'assigned', 'manager', False),
}
ACTION_LABELS = {
    'qc': '점검 완료', 'rescan': '재촬영 요청', 'assign': '판독의 배정',
    'rescan_assigned': '재촬영 요청', 'rescan_reading': '재촬영 요청',
    'series_added': '영상 추가 및 재점검',
    'start': '판독 시작', 'submit': '판독 제출', 'complete': '최종 확정',
    'return': '보완 요청', 'unlock': '잠금 해제',
}
RESCAN_ACTIONS = {'rescan', 'rescan_assigned', 'rescan_reading'}
REASON_REQUIRED = RESCAN_ACTIONS | {'return', 'unlock'}


class WorkflowError(ValueError):
    pass


def workflow_of(study):
    return {'status': 'received', 'revision': 0, 'assignee_uid': None,
            'lock_owner': None, 'report': None, **(study.get('workflow') or {})}


def available_actions(study, user):
    w = workflow_of(study)
    if not user.get('uid'):
        return []
    return [a for a, (source, _, role, assigned) in RULES.items()
            if w['status'] == source and user.get('role') == role
            and (not assigned or w['assignee_uid'] == user['uid'])
            and (a not in {'submit', 'rescan_reading'} or w['lock_owner'] == user['uid'])]


def transition(study, user, action, expected_revision, *, assignee_uid=None,
               reason='', report=''):
    """Pure transition: no I/O; caller must validate assign target separately."""
    w = deepcopy(workflow_of(study))
    if action not in RULES:
        raise WorkflowError('알 수 없는 상태 변경입니다.')
    source, target, role, assigned = RULES[action]
    uid = user.get('uid')
    if not uid or user.get('role') != role:
        raise PermissionError('해당 상태 변경 권한이 없습니다.')
    if expected_revision != w['revision']:
        raise WorkflowError('다른 사용자가 상태를 변경했습니다. 목록을 새로고침하세요.')
    if w['status'] != source:
        raise WorkflowError('현재 상태에서 허용되지 않는 변경입니다.')
    if assigned and w['assignee_uid'] != uid:
        raise PermissionError('배정된 판독의만 수행할 수 있습니다.')
    if action == 'start' and w['lock_owner'] is not None:
        raise WorkflowError('이미 판독 잠금이 설정되어 있습니다.')
    if action in {'submit', 'rescan_reading'} and w['lock_owner'] != uid:
        raise PermissionError('판독 잠금 소유자만 제출할 수 있습니다.')
    reason = str(reason or '').strip()
    report = str(report or '').strip()
    if len(reason) > 1000 or len(report) > 10000:
        raise WorkflowError('사유 또는 판독 메모가 너무 깁니다.')
    if action in REASON_REQUIRED and not reason:
        raise WorkflowError('변경 사유를 입력하세요.')
    if action == 'assign':
        if not isinstance(assignee_uid, str) or not assignee_uid.strip():
            raise WorkflowError('판독의를 선택하세요.')
        w['assignee_uid'] = assignee_uid
    if action == 'start':
        w['lock_owner'] = uid
    if action == 'submit':
        if not report:
            raise WorkflowError('판독 요약을 입력하세요.')
        w['report'] = {'text': report, 'author_uid': uid}
    if action in ({'submit', 'unlock', 'return', 'complete'} | RESCAN_ACTIONS):
        w['lock_owner'] = None
    if action in RESCAN_ACTIONS:
        w['assignee_uid'] = None
        w['report'] = None
    w['status'] = target
    w['revision'] += 1
    event = {'action': action, 'previous_status': source, 'new_status': target,
             'revision': w['revision'], 'actor_uid': uid, 'actor_role': role,
             'assignee_uid': w['assignee_uid'], 'reason': reason,
             'actor_email': user.get('email') or ''}
    if action in {'submit', 'complete', 'return'}:
        event['report'] = deepcopy(w['report'])
    return w, event


def ai_visible(study, user):
    """AI-derived outputs are available only after a human submits a report."""
    w = workflow_of(study)
    if not user.get('uid') or w['status'] not in ('submitted', 'completed') or not w.get('report'):
        return False
    return user.get('role') == 'manager' or (
        user.get('role') == 'reviewer' and w['assignee_uid'] == user['uid'])


def series_addition(study, user):
    """Return workflow and optional audit event for a genuine new image upload."""
    if user.get('role') != 'registrar' or not user.get('uid'):
        raise PermissionError('등록 담당자만 영상을 추가할 수 있습니다.')
    w = deepcopy(workflow_of(study))
    status = w['status']
    if status == 'received':
        return w, None
    if status == 'completed':
        raise WorkflowError('판독 완료 검사에는 영상을 추가할 수 없습니다. 새 검사로 등록하세요.')
    if status not in ('qc_complete', 'assigned'):
        raise WorkflowError('현재 검사에는 영상을 추가할 수 없습니다. 관리자에게 문의하세요.')
    w.update(status='received', assignee_uid=None, lock_owner=None, report=None,
             revision=w['revision'] + 1)
    event = {'action': 'series_added', 'previous_status': status, 'new_status': 'received',
             'revision': w['revision'], 'actor_uid': user['uid'], 'actor_role': user['role'],
             'actor_email': user.get('email') or '', 'assignee_uid': None,
             'reason': '새 영상 추가: 재점검 필요'}
    return w, event


def _check_reviewer(uid):
    from firebase_admin import auth
    from firebase_service import initialize_firebase
    import streamlit as st
    if not uid:
        raise WorkflowError('판독의를 선택하세요.')
    try:
        account = auth.get_user(uid, app=initialize_firebase())
    except auth.UserNotFoundError as exc:
        raise WorkflowError('존재하지 않는 판독의입니다.') from exc
    claims = account.custom_claims or {}
    allowed = uid in st.secrets['firebase'].get('allowed_uids', []) or claims.get('neuroscope_access') is True
    if account.disabled or not allowed or claims.get('role') != 'reviewer':
        raise WorkflowError('유효한 판독의 계정만 배정할 수 있습니다.')


def apply_transition(study_uid, user, action, expected_revision, **kwargs):
    from firebase_admin import firestore
    from firebase_service import get_db, require_role
    if action not in RULES:
        raise WorkflowError('알 수 없는 상태 변경입니다.')
    require_role(user, RULES[action][2])
    if action == 'assign':
        _check_reviewer(kwargs.get('assignee_uid'))
    db = get_db()
    study_ref = db.collection('studies').document(study_uid)
    # A revision-specific event ID prevents duplicate history for one transition.
    transaction = db.transaction()

    @firestore.transactional
    def commit(tx):
        snap = study_ref.get(transaction=tx)
        if not snap.exists:
            raise WorkflowError('등록된 검사가 없습니다.')
        w, event = transition(snap.to_dict() or {}, user, action, expected_revision, **kwargs)
        w['updated_at'] = firestore.SERVER_TIMESTAMP
        event.update(study_uid=study_uid, created_at=firestore.SERVER_TIMESTAMP)
        event_ref = db.collection('history').document(f'{study_uid}_{w["revision"]}')
        tx.update(study_ref, {'workflow': w})
        tx.create(event_ref, event)
        return w['status']

    from dicom_service import storage_lock
    with storage_lock():
        return commit(transaction)
