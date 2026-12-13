"""Streamlit worklist and study workflow, using existing studies documents."""
import streamlit as st
from google.cloud.firestore_v1.base_query import FieldFilter

from firebase_service import get_db, require_role
from workflow_service import (ACTION_LABELS, STATUS_LABELS, REASON_REQUIRED,
                              WorkflowError, apply_transition, available_actions, workflow_of)


def _ai_reading_notice(study_uid, db):
    """MTA 판독 입력이 없으면 안내만 한다. AI 실패나 분석 대상이 아닌 영상 때문에 판독 제출이 막히면 안 된다."""
    try:
        import ai_service
        if not ai_service.has_reading(study_uid, db):
            st.info(ai_service.NO_READING_NOTICE)
    except Exception:
        pass


def show_workflow(user):
    require_role(user, 'registrar', 'reviewer', 'manager')
    st.title('검사 업무 관리')
    st.caption('교육용 모의 PACS · 실제 진료나 진단에 사용하지 않습니다.')
    db = get_db()
    try:
        studies = {d.id: d.to_dict() or {} for d in db.collection('studies').stream()}
    except Exception as exc:
        st.error(f'검사 목록 조회 실패: {type(exc).__name__}')
        return
    if not studies:
        st.info('등록된 검사가 없습니다. 먼저 영상을 등록하세요.')
        return
    status = st.selectbox('상태 필터', ['all', *STATUS_LABELS],
                          format_func=lambda x: '전체' if x == 'all' else STATUS_LABELS[x])
    query = st.text_input('검사 검색 (환자 코드, 검사 UID)').strip().casefold()
    mine = user['role'] == 'reviewer' and st.checkbox('내게 배정된 검사만 보기')
    choices = {uid: s for uid, s in studies.items()
               if (status == 'all' or workflow_of(s)['status'] == status)
               and (not mine or workflow_of(s)['assignee_uid'] == user['uid'])
               and query in f"{uid} {s.get('patient_id', '')}".casefold()}
    if not choices:
        st.info('검색 조건에 맞는 검사가 없습니다.')
        return
    st.dataframe([{'검사 UID': uid, '환자 코드': s.get('patient_id', ''),
                   '상태': STATUS_LABELS.get(workflow_of(s)['status'], '알 수 없음'),
                   '배정': '배정됨' if workflow_of(s)['assignee_uid'] else '미배정'}
                  for uid, s in choices.items()], hide_index=True, width='stretch')
    uid = st.selectbox('관리할 검사', list(choices),
                       format_func=lambda x: f"{choices[x].get('patient_id', '')} · {x}")
    study = choices[uid]
    w = workflow_of(study)
    st.write('현재 상태:', STATUS_LABELS.get(w['status'], w['status']))
    st.write('잠금:', '판독 중' if w['lock_owner'] else '없음')
    actions = available_actions(study, user)
    if actions:
        action = st.selectbox('업무 동작', actions, format_func=ACTION_LABELS.__getitem__,
                              key=f'workflow_action_{uid}_{w["revision"]}')
        assignee = None
        if action == 'assign':
            try:
                reviewers = {d.id: d.to_dict() or {} for d in db.collection('users').where(filter=FieldFilter('role', '==', 'reviewer')).stream()}
            except Exception as exc:
                st.error(f'판독의 목록 조회 실패: {type(exc).__name__}')
                return
            if not reviewers:
                st.info('판독의 계정으로 먼저 로그인하여 사용자 목록을 등록하세요.')
                return
            assignee = st.selectbox('판독 담당자', list(reviewers),
                                    format_func=lambda u: reviewers[u].get('name') or reviewers[u].get('email') or u)
        if action == 'submit':
            _ai_reading_notice(uid, db)
        with st.form(f'workflow_{uid}_{w["revision"]}_{action}'):
            reason = st.text_area('변경 사유' + (' (필수)' if action in REASON_REQUIRED else ''), max_chars=1000)
            report = st.text_area('판독 요약 (필수)', max_chars=10000) if action == 'submit' else ''
            submitted = st.form_submit_button(ACTION_LABELS[action], type='primary')
        if submitted:
            try:
                apply_transition(uid, user, action, w['revision'], assignee_uid=assignee,
                                 reason=reason, report=report)
            except (WorkflowError, PermissionError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f'상태 저장 실패: {type(exc).__name__}')
            else:
                st.rerun()
    else:
        st.info('현재 역할과 상태에서는 변경할 수 없습니다.')
    # Detailed review text is only visible to the assigned reviewer or manager.
    if user['role'] == 'manager' or (user['role'] == 'reviewer' and w['assignee_uid'] == user['uid']):
        if w['report']:
            st.subheader('최근 제출 판독 요약')
            st.text(w['report']['text'])
        try:
            events = [d.to_dict() or {} for d in db.collection('history').where(filter=FieldFilter('study_uid', '==', uid)).stream()]
            events.sort(key=lambda e: e.get('revision', 0), reverse=True)
            if events:
                st.subheader('상태 변경 이력')
                st.dataframe([{'순서': e.get('revision'), '동작': ACTION_LABELS.get(e.get('action'), e.get('action')),
                               '이전': STATUS_LABELS.get(e.get('previous_status')),
                               '이후': STATUS_LABELS.get(e.get('new_status')),
                               '역할': e.get('actor_role'), '작성자': e.get('actor_email') or e.get('actor_uid'), '사유': e.get('reason'),
                               '시각': str(e.get('created_at', ''))} for e in events], hide_index=True, width='stretch')
                for event in events:
                    if event.get('action') == 'submit' and event.get('report'):
                        with st.expander(f"제출 원문 · 이력 {event.get('revision')}"):
                            st.text(event['report']['text'])
                            st.caption(str(event.get('created_at', '')))
        except Exception as exc:
            st.error(f'이력 조회 실패: {type(exc).__name__}')
