"""Native MRI slice processing history UI."""
import streamlit as st
from ai.viewer_panel import render, draw_rect, to_rgb, to_uint8
from processing_service import (WRITE_ROLES, slice_identity, save_record,
                                list_records, replay_record, processing_access)


def show_processing_history(user, series, ds, arr, panel_record, *, key):
    st.subheader('영상처리 기록 저장 및 재현')
    try:
        identity = slice_identity(series['study_uid'], series['series_uid'],
                                  ds.get('SOPInstanceUID'), arr, ds.get('PixelSpacing'))
    except ValueError as exc:
        st.error(str(exc))
        return
    try:
        can_save = processing_access(user, identity)
    except (ValueError, PermissionError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f'권한 확인 실패: {type(exc).__name__}')
        return
    if can_save:
        if st.button('현재 처리 결과 저장', key=f'{key}_save', disabled=panel_record is None):
            try:
                ref = save_record(user, identity, arr, panel_record)
                st.success(f'처리 결과 저장 완료: {ref}')
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f'처리 기록 저장 실패: {type(exc).__name__}')
    else:
        st.caption('현재 검사 상태 또는 역할에서는 처리 기록을 조회만 할 수 있습니다.')
    st.caption('현재 SOP 단면의 기록만 조회합니다. 원본 DICOM은 변경하지 않습니다.')
    if not st.checkbox('저장된 처리 이력 보기', key=f'{key}_history'):
        return
    try:
        rows = list_records(user, identity)
        if not rows:
            st.info('이 단면에 저장된 기록이 없습니다.')
            return
        choices = {row['id']: row for row in rows}
        selected = st.selectbox('저장 기록', list(choices), key=f'{key}_record',
            format_func=lambda rid: f"{choices[rid].get('algorithm')} · {choices[rid].get('created_at')} · {rid[:8]}")
        saved = choices[selected]
        st.json(saved['record'], expanded=False)
        if st.button('저장 조건으로 다시 계산', key=f'{key}_replay'):
            processing_access(user, identity)
            result, fresh, same = replay_record(user, saved, identity, arr)
            a, b = st.columns(2)
            roi = fresh['roi']
            a.image(draw_rect(to_rgb(to_uint8(result['input'])), roi), caption='재현: 처리 전', width='stretch')
            b.image(draw_rect(render(result), roi), caption='재현: 처리 후', width='stretch')
            if same:
                st.success('저장 당시의 처리 출력 해시와 일치합니다.')
            else:
                st.warning('출력 해시가 다릅니다. 라이브러리 버전과 실행 환경을 확인하세요.')
            st.json(fresh, expanded=False)
    except (ValueError, PermissionError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f'처리 이력 조회 또는 재현 실패: {type(exc).__name__}')
