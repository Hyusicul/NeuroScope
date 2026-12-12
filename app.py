import streamlit as st
from pacs_viewer import (
    show_dashboard,
    show_patients,
    show_viewer
)
from firebase_service import (
    require_login,
    show_account
)

from dicom_service import show_upload
from workflow_view import show_workflow

st.set_page_config(
    page_title="NeuroScope",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# NeuroScope 디자인 설정
# ==========================================

st.markdown("""
<style>

    .stApp {
        background-color: #101620;
        color: #EAF1F8;
    }

    [data-testid="stSidebar"] {
        background-color: #1C2735;
        border-right: 1px solid #304358;
    }

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    h1, h2, h3 {
        color: #EAF1F8 !important;
        letter-spacing: -0.5px;
    }

    [data-testid="stMetric"] {
        background-color: #1C2939;
        border: 1px solid #304358;
        padding: 22px;
        border-radius: 12px;
        min-height: 125px;
    }

    [data-testid="stMetricLabel"] {
        color: #A8BBCF;
    }

    [data-testid="stMetricValue"] {
        color: #85C5ED;
        font-weight: 700;
    }

    [data-testid="stSidebar"] label {
        padding: 8px 5px;
    }

    .brand-title {
        font-size: 26px;
        font-weight: 800;
        color: #85C5ED;
        letter-spacing: -1px;
        margin-bottom: 4px;
    }

    .brand-caption {
        font-size: 12px;
        color: #91A8BD;
    }

    .section-label {
        color: #85C5ED;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 2px;
        margin-bottom: 10px;
    }

    .empty-panel {
        background-color: #1C2939;
        border: 1px solid #304358;
        border-radius: 12px;
        padding: 35px 20px;
        text-align: center;
        min-height: 140px;
        color: #A8BBCF;
    }

    .empty-icon {
        font-size: 30px;
        margin-bottom: 14px;
        color: #85C5ED;
    }

    .feature-card {
        background-color: #1C2939;
        border: 1px solid #304358;
        border-radius: 12px;
        padding: 24px;
        min-height: 165px;
    }

    .feature-card h3 {
        font-size: 19px;
        margin-bottom: 12px;
    }

    .feature-card p {
        font-size: 14px;
        color: #A8BBCF;
        line-height: 1.7;
    }

    .feature-icon {
        font-size: 26px;
        color: #85C5ED;
        margin-bottom: 12px;
    }

    hr {
        border-color: #304358 !important;
    }

    .stButton > button {
        background-color: #294660;
        border: 1px solid #426581;
        color: #EAF1F8;
        border-radius: 8px;
    }

    .stButton > button:hover {
        background-color: #365C7C;
        border-color: #85C5ED;
        color: white;
    }
    /* 상단 헤더 */
    [data-testid="stHeader"] {
        background-color: #101620 !important;
        border-bottom: 1px solid #263547;
    }

    [data-testid="stToolbar"] {
        color: #EAF1F8 !important;
    }

    /* 사이드바 글자 색상 */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #C8D8E8 !important;
    }

    /* 사이드바 메뉴 디자인 */
    [data-testid="stSidebar"] 
    [data-testid="stRadio"] label {
        background-color: transparent;
        border-radius: 8px;
        padding: 10px 14px !important;
        margin-bottom: 3px;
        transition: background-color 0.2s;
        cursor: pointer;
    }

    [data-testid="stSidebar"]
    [data-testid="stRadio"] label:hover {
        background-color: #263B50;
    }

    [data-testid="stSidebar"]
    [data-testid="stRadio"] label:has(input:checked) {
        background-color: #294660;
        border-left: 3px solid #85C5ED;
    }

    [data-testid="stSidebar"]
    [data-testid="stRadio"] label:has(input:checked) p {
        color: #85C5ED !important;
        font-weight: 600;
    }

    /* 불필요하게 넓은 여백 축소 */
    .block-container {
        padding-top: 4.5rem !important;
        padding-bottom: 1.5rem !important;
    }

    [data-testid="stVerticalBlock"] {
        gap: 0.85rem;
    }

    [data-testid="stMetric"] {
        min-height: 110px;
        padding: 18px;
    }

    .empty-panel {
        min-height: 120px;
        padding: 24px 20px;
    }

    hr {
        margin-top: 15px !important;
        margin-bottom: 15px !important;
    }
</style>
""", unsafe_allow_html=True)

user = require_login()


# ==========================================
# 사이드바
# ==========================================

with st.sidebar:

    st.markdown("""
        <div class="brand-title">🧠 NeuroScope</div>
        <div class="brand-caption">
            BRAIN MRI ANALYSIS PACS
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.caption("WORKSPACE")

    role = user["role"]

    if role == "registrar":

        menus = [
            "대시보드",
            "환자 관리",
            "영상 등록",
            "MRI 뷰어"
        ]

    elif role == "reviewer":

        menus = [
            "대시보드",
            "환자 관리",
            "MRI 뷰어",
            "AI 분석",
            "검사 비교",
            "검토 이력"
        ]

    elif role == "manager":

        menus = [
            "대시보드",
            "환자 관리",
            "MRI 뷰어",
            "AI 분석",
            "검사 비교",
            "검토 이력"
        ]

    else:

        st.error("사용자 역할이 올바르지 않습니다.")

        st.stop()

    menus.insert(2, "검사 업무 관리")

    menu = st.radio(
        "메뉴",
        menus,
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("SYSTEM")

    st.markdown("NeuroScope v0.7")

    st.caption("Educational PACS")


show_account(user)

# ==========================================
# 대시보드
# ==========================================

if menu == "대시보드":

    show_dashboard(user)


# ==========================================
# 환자 관리
# ==========================================

elif menu == "환자 관리":

    show_patients(user)


# ==========================================
# 영상 등록
# ==========================================

elif menu == "영상 등록":

    show_upload(user)


elif menu == "검사 업무 관리":

    show_workflow(user)

# ==========================================
# MRI 뷰어
# ==========================================

elif menu == "MRI 뷰어":

    show_viewer(user)


# ==========================================
# AI 분석
# ==========================================

elif menu == "AI 분석":

    st.caption("NEUROSCOPE / AI ANALYSIS")
    st.title("AI 분석")
    st.write("AI 기반 뇌 구조 분할 및 정량 분석을 수행합니다.")

    st.info("AI 모델 연동 기능 개발 예정")


# ==========================================
# 검사 비교
# ==========================================

elif menu == "검사 비교":

    st.caption("NEUROSCOPE / COMPARISON")
    st.title("검사 비교")
    st.write("과거 검사와 현재 검사 결과를 비교합니다.")

    st.info("검사 비교 기능 개발 예정")


# ==========================================
# 검토 이력
# ==========================================

elif menu == "검토 이력":

    st.caption("NEUROSCOPE / HISTORY")
    st.title("검토 이력")
    st.write("AI 분석 결과 및 사용자 검토 기록을 조회합니다.")

    st.info("검토 이력 관리 기능 개발 예정")


# ==========================================
# 하단 안내
# ==========================================

st.divider()

st.caption(
    "© 2026 NeuroScope | Educational Brain MRI PACS"
    " · 실제 임상 진단을 목적으로 하지 않습니다."
)
