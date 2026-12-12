"""Read-only review history screen."""
import streamlit as st
from firebase_service import require_role
from workflow_service import STATUS_LABELS, ACTION_LABELS
from history_service import list_studies, load_history, format_kst


def show_review_history(user):
    require_role(user, 'reviewer', 'manager')
    st.caption('NEUROSCOPE / REVIEW HISTORY')
    st.title('검토 이력')
    st.write('검사별 업무 변경, 판독 제출 원문 및 영상처리 기록을 조회합니다.')
    st.caption('읽기 전용 · 교육용 PACS · 표시 시각: 한국 표준시(KST)')
    search = st.text_input('환자 코드 또는 검사 UID', key='history_search')
    status = st.selectbox('검사 상태', ['all', *STATUS_LABELS],
                         format_func=lambda x: '전체' if x == 'all' else STATUS_LABELS[x], key='history_status')
    try:
        rows = list_studies(user, search, status)
    except Exception as exc:
        st.error(f'검사 목록 조회 실패: {type(exc).__name__}')
        return
    a, b, c = st.columns(3)
    a.metric('검색 결과', len(rows))
    b.metric('판독 제출', sum(r['status'] == 'submitted' for r in rows))
    c.metric('판독 완료', sum(r['status'] == 'completed' for r in rows))
    if not rows:
        st.info('조회 가능한 검사가 없습니다.')
        return
    st.dataframe([{'환자 코드': r['patient_id'], '검사 UID': r['study_uid'],
                   '검사일': r['study_date'], '상태': STATUS_LABELS.get(r['status'], r['status']),
                   '최근 변경': format_kst(r['updated_at'])} for r in rows], hide_index=True, width='stretch')
    choices = {r['study_uid']: r for r in rows}
    uid = st.selectbox('이력을 조회할 검사', list(choices),
                       format_func=lambda x: f"{choices[x]['patient_id']} · {x}", key='history_study')
    try:
        data = load_history(uid, user)
    except (PermissionError, ValueError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f'이력 조회 실패: {type(exc).__name__}')
        return
    st.write('현재 상태:', STATUS_LABELS.get(data['status'], data['status']))
    workflow_tab, report_tab, processing_tab, ai_tab = st.tabs(['상태 변경', '판독 제출 원문', '영상처리', 'AI 분석 기록'])
    with workflow_tab:
        events = data['events']
        if events:
            st.dataframe([{'순서': e.get('revision'), '동작': ACTION_LABELS.get(e.get('action'), e.get('action')),
                           '이전': STATUS_LABELS.get(e.get('previous_status'), e.get('previous_status')),
                           '이후': STATUS_LABELS.get(e.get('new_status'), e.get('new_status')),
                           '작성자': e.get('actor_email') or e.get('actor_uid'), '역할': e.get('actor_role'),
                           '사유': e.get('reason'), '시각': format_kst(e.get('created_at'))} for e in events], hide_index=True, width='stretch')
        else:
            st.info('상태 변경 기록이 없습니다.')
    with report_tab:
        reports = [e for e in data['events'] if e.get('action') == 'submit' and isinstance(e.get('report'), dict)]
        if not reports:
            st.info('제출된 판독 원문이 없습니다.')
        for e in reports:
            with st.expander(f"제출 이력 {e.get('revision')} · {format_kst(e.get('created_at'))}"):
                st.caption(str(e.get('actor_email') or e.get('actor_uid') or '미기록'))
                st.text(str(e['report'].get('text', '')))
    with processing_tab:
        records = data['processing']
        if records:
            st.dataframe([{'알고리즘': r.get('algorithm'), '시리즈 UID': r.get('series_uid'),
                           'SOP UID': r.get('sop_uid'), '작성자': r.get('actor_email') or r.get('actor_uid'),
                           '시각': format_kst(r.get('created_at'))} for r in records], hide_index=True, width='stretch')
            by_id = {r['id']: r for r in records}
            rid = st.selectbox('처리 기록 상세', list(by_id), key='history_processing_record',
                               format_func=lambda x: f"{by_id[x].get('algorithm')} · {x[:8]}")
            st.json(by_id[rid].get('record', {}), expanded=False)
            st.caption('동일 조건 재계산은 MRI 뷰어에서 해당 SOP 단면을 선택하세요.')
        else:
            st.info('저장된 영상처리 기록이 없습니다.')
    with ai_tab:
        if not data['ai_visible']:
            st.info('판독 제출 및 권한 확인 후 AI 분석 기록을 조회할 수 있습니다.')
        elif not data['ai_records']:
            st.info('저장된 AI 분석 기록이 없습니다.')
        else:
            st.dataframe([{'시리즈 UID': r.get('series_uid'), '모델': r.get('model'), '실행 상태': r.get('status'),
                           '실행자': r.get('run_by_uid'), '소요 시간(초)': r.get('inference_time_sec'),
                           '영상 수': r.get('file_count'), '설정': str(r.get('synthseg_settings') or {}),
                           '시각': format_kst(r.get('updated_at') or r.get('created_at'))} for r in data['ai_records']], hide_index=True, width='stretch')
            st.caption('시리즈별 최근 실행 기록입니다. 재분석하면 이전 실행 기록을 대체합니다. 정량 결과는 AI 분석 메뉴에서 확인하세요.')

        if data['ai_visible']:
            st.subheader('시리즈별 최근 MTA 판독 입력')
            st.caption('작성자와 저장 시각만 표시합니다. 재입력하면 이전 기록을 대체합니다.')
            if data['readings']:
                st.dataframe([{'시리즈 UID': r.get('series_uid'), '작성자': r.get('reviewer_email') or r.get('reviewer_uid'), '저장 시각': format_kst(r.get('updated_at'))} for r in data['readings']], hide_index=True, width='stretch')
            else:
                st.info('저장된 MTA 입력이 없습니다.')
