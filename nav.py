"""사이드바 메뉴 이동 (새로고침 없이).

링크로 이동하면 페이지가 다시 열려 로그인 세션이 풀리므로, 버튼 콜백에서 메뉴 상태만 바꾼다.
"""
import streamlit as st

MENU_KEY = "nav_menu"
AI_SERIES_KEY = "ai_series"  # ai_view의 MRI 시리즈 선택 상자 key


def go(menu: str, **state) -> None:
    """버튼 on_click용. 메뉴를 바꾸고, 이동할 화면의 위젯 값(state)을 미리 넣어 둔다."""
    st.session_state[MENU_KEY] = menu
    for key, value in state.items():
        st.session_state[key] = value
