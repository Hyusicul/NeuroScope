import json
import traceback
from pathlib import Path
import secrets

import streamlit as st
import requests
import firebase_admin

from firebase_admin import credentials, auth, firestore

VALID_ROLES = ("registrar", "reviewer", "manager")

ROLE_NAMES = {
    "registrar": "등록 담당자",
    "reviewer": "판독의",
    "manager": "판독 관리자"
}

# ==========================================
# Firebase 초기화
# ==========================================

@st.cache_resource
def initialize_firebase():

    key_path = (
        Path(__file__).resolve().parent
        / "serviceAccountKey.json"
    )

    project_id = st.secrets["firebase"]["project_id"]

    # 클라우드 배포 환경
    if "firebase_admin" in st.secrets:

        service_account = json.loads(
            st.secrets["firebase_admin"]["service_account_json"]
        )

        cred = credentials.Certificate(service_account)

    # 기존 로컬 개발 환경
    elif key_path.exists():

        cred = credentials.Certificate(str(key_path))

    else:

        raise FileNotFoundError(
            "Firebase 서비스 계정 설정이 없습니다."
        )

    if cred.project_id != project_id:

        raise ValueError("Firebase 프로젝트 ID 불일치")

    try:

        app = firebase_admin.get_app()

    except ValueError:

        app = firebase_admin.initialize_app(
            cred,
            {"projectId": project_id}
        )

    return app


# ==========================================
# Firestore 연결
# ==========================================

@st.cache_resource
def get_db():
    app = initialize_firebase()
    return firestore.client(app=app)


# ==========================================
# Firebase REST API
# ==========================================

def firebase_request(endpoint, payload):

    api_key = st.secrets["firebase"]["api_key"]

    url = (
        "https://identitytoolkit.googleapis.com/v1/"
        f"accounts:{endpoint}"
    )

    return requests.post(
        url,
        params={"key": api_key},
        json=payload,
        headers={"X-Firebase-Locale": "ko"},
        timeout=15
    )


# ==========================================
# 사용자 인증 및 접근 권한 확인
# ==========================================

def verify_user(id_token):

    user = auth.verify_id_token(
        id_token,
        app=initialize_firebase(),
        check_revoked=True
    )

    allowed_uids = st.secrets["firebase"]["allowed_uids"]

    manually_allowed = user["uid"] in allowed_uids

    registered_user = (
        user.get("neuroscope_access") is True
    )

    if not manually_allowed and not registered_user:
        raise PermissionError("접근 권한이 없습니다.")

    role = user.get("role")

    if role not in VALID_ROLES:
        raise PermissionError(
            "사용자 역할이 설정되지 않았습니다."
        )

    user["role"] = role

    return user

def require_role(user, *allowed_roles):

    role = user.get("role")

    if role not in VALID_ROLES:
        raise PermissionError(
            "유효하지 않은 사용자 역할입니다."
        )

    if role not in allowed_roles:
        raise PermissionError(
            "해당 기능을 사용할 권한이 없습니다."
        )


# ==========================================
# 이메일 및 비밀번호 로그인
# ==========================================

def login_user(email, password):

    response = firebase_request(
        "signInWithPassword",
        {
            "email": email.strip(),
            "password": password,
            "returnSecureToken": True
        }
    )

    if not response.ok:
        raise ValueError("Firebase 로그인 실패")

    result = response.json()

    id_token = result["idToken"]

    user = verify_user(id_token)

    return id_token, user


# ==========================================
# 회원가입
# ==========================================

def register_user(
    name,
    email,
    password,
    invite_code
):

    correct_code = str(
        st.secrets["firebase"]["invite_code"]
    )

    if not correct_code:
        raise PermissionError("회원가입이 비활성화되었습니다.")

    valid_code = secrets.compare_digest(
        invite_code.strip().encode("utf-8"),
        correct_code.encode("utf-8")
    )

    if not valid_code:
        raise PermissionError(
            "회원가입 초대코드가 올바르지 않습니다."
        )

    if len(password) < 8:
        raise ValueError(
            "비밀번호는 8자 이상이어야 합니다."
        )

    app = initialize_firebase()

    # Firebase Authentication 계정 생성
    user = auth.create_user(
        email=email.strip(),
        password=password,
        display_name=name.strip(),
        app=app
    )

    # NeuroScope 접근 권한 부여
    try:
        auth.set_custom_user_claims(
    user.uid,
    {
        "neuroscope_access": True,
        "role": "reviewer"
    },
    app=app
)

    except Exception:
        # 권한 부여 실패 시 생성한 계정 정리
        try:
            auth.delete_user(
                user.uid,
                app=app
            )
        except Exception:
            pass

        raise

    return user.uid


# ==========================================
# 비밀번호 재설정 이메일 발송
# ==========================================

def reset_password(email):

    response = firebase_request(
        "sendOobCode",
        {
            "requestType": "PASSWORD_RESET",
            "email": email.strip()
        }
    )

    if response.ok:
        return

    error_message = (
        response.json()
        .get("error", {})
        .get("message", "")
    )

    # 계정 존재 여부를 외부에 노출하지 않음
    if error_message.startswith("EMAIL_NOT_FOUND"):
        return

    raise ValueError(
        "비밀번호 재설정 요청 실패"
    )


# ==========================================
# Firestore 사용자 기록 저장
# ==========================================

def save_user(user):

    db = get_db()

    db.collection("users").document(
        user["uid"]
    ).set(
        {
            "uid": user["uid"],
            "name": user.get("name", ""),
            "email": user.get("email", ""),
            "role": user["role"],
            "last_login": firestore.SERVER_TIMESTAMP
        },
        merge=True
    )

# ==========================================
# 로그인 화면
# ==========================================

def show_login():

    st.markdown("""
    <div style="
        text-align:center;
        padding-top:15px;
        padding-bottom:20px;
    ">
        <div style="font-size:52px;">🧠</div>
        <div style="
            font-size:38px;
            font-weight:800;
            color:#85C5ED;
        ">
            NeuroScope
        </div>
        <div style="
            color:#A8BBCF;
            font-size:13px;
            letter-spacing:2px;
        ">
            BRAIN MRI ANALYSIS PACS
        </div>
    </div>
    """, unsafe_allow_html=True)

    left, center, right = st.columns([1, 1.6, 1])

    with center:

        with st.container(border=True):

            login_tab, signup_tab, reset_tab = st.tabs(
                [
                    "로그인",
                    "회원가입",
                    "비밀번호 재설정"
                ]
            )

            # ==============================
            # 로그인 탭
            # ==============================

            with login_tab:

                st.subheader("로그인")

                st.caption(
                    "NeuroScope 워크스페이스에 접속하세요."
                )

                with st.form(
                    "login_form",
                    clear_on_submit=True
                ):

                    email = st.text_input(
                        "이메일",
                        placeholder="이메일 주소"
                    )

                    password = st.text_input(
                        "비밀번호",
                        type="password",
                        placeholder="비밀번호 입력"
                    )

                    submitted = st.form_submit_button(
                        "로그인",
                        use_container_width=True,
                        type="primary"
                    )

                if submitted:

                    if not email.strip() or not password:

                        st.warning(
                            "이메일과 비밀번호를 입력하세요."
                        )

                    else:

                        try:

                            with st.spinner("로그인 중..."):

                                id_token, user = login_user(
                                    email,
                                    password
                                )

                                save_user(user)

                            st.session_state[
                                "id_token"
                            ] = id_token

                            st.rerun()

                        except PermissionError:

                            st.error(
                                "NeuroScope 접근 권한이 없습니다."
                            )

                        except ValueError:

                            st.error(
                                "로그인에 실패했습니다. "
                                "계정 정보를 확인해 주세요."
                            )

                        except Exception as e:

                            st.error("Firebase 연결에 실패했습니다.")

                            st.caption(
                                f"오류 유형: {type(e).__name__}"
                            )

                            frames = traceback.extract_tb(
                                e.__traceback__
                            )

                            for frame in frames:
                                print(
                                    f"{Path(frame.filename).name}:"
                                    f"{frame.lineno} "
                                    f"{frame.name}",
                                    flush=True
                                )

                            required_settings = {
                                "firebase": [
                                    "project_id",
                                    "api_key",
                                    "allowed_uids",
                                    "invite_code"
                                ],
                                "firebase_admin": [
                                    "service_account_json"
                                ]
                            }

                            for section, keys in required_settings.items():
                                for key in keys:
                                    if key not in st.secrets.get(section, {}):
                                        print(
                                            f"Missing setting: {section}.{key}",
                                            flush=True
                                        )

            # ==============================
            # 회원가입 탭
            # ==============================

            with signup_tab:

                st.subheader("회원가입")

                st.caption(
                    "초대코드를 발급받은 사용자만 "
                    "가입할 수 있습니다."
                )

                with st.form(
                    "signup_form",
                    clear_on_submit=True
                ):

                    name = st.text_input(
                        "이름",
                        placeholder="이름 입력"
                    )

                    signup_email = st.text_input(
                        "이메일",
                        placeholder="이메일 주소"
                    )

                    signup_password = st.text_input(
                        "비밀번호",
                        type="password",
                        placeholder="8자 이상"
                    )

                    confirm_password = st.text_input(
                        "비밀번호 확인",
                        type="password",
                        placeholder="비밀번호 다시 입력"
                    )

                    invite_code = st.text_input(
                        "회원가입 초대코드",
                        type="password",
                        placeholder="발급받은 초대코드"
                    )

                    signup_submitted = (
                        st.form_submit_button(
                            "회원가입",
                            use_container_width=True,
                            type="primary"
                        )
                    )

                if signup_submitted:

                    if not all([
                        name.strip(),
                        signup_email.strip(),
                        signup_password,
                        confirm_password,
                        invite_code.strip()
                    ]):

                        st.warning(
                            "모든 항목을 입력하세요."
                        )

                    elif len(signup_password) < 8:

                        st.warning(
                            "비밀번호는 8자 이상이어야 합니다."
                        )

                    elif signup_password != confirm_password:

                        st.warning(
                            "비밀번호가 일치하지 않습니다."
                        )

                    else:

                        try:

                            with st.spinner("회원가입 중..."):

                                register_user(
                                    name,
                                    signup_email,
                                    signup_password,
                                    invite_code
                                )

                            st.success(
                                "회원가입에 성공했습니다! "
                                "로그인 탭에서 접속하세요."
                            )

                        except PermissionError:

                            st.error(
                                "초대코드가 올바르지 않습니다."
                            )

                        except auth.EmailAlreadyExistsError:

                            st.error(
                                "이미 사용 중인 이메일입니다."
                            )

                        except ValueError:

                            st.error(
                                "이메일 형식 또는 "
                                "비밀번호를 확인하세요."
                            )

                        except Exception as e:

                            st.error(
                                "회원가입에 실패했습니다."
                            )

                            st.caption(
                                f"오류 유형: {type(e).__name__}"
                            )

            # ==============================
            # 비밀번호 재설정 탭
            # ==============================

            with reset_tab:

                st.subheader("비밀번호 재설정")

                st.caption(
                    "가입한 이메일 주소를 입력하면 "
                    "비밀번호 재설정 링크를 보내드립니다."
                )

                with st.form(
                    "reset_form",
                    clear_on_submit=True
                ):

                    reset_email = st.text_input(
                        "이메일",
                        placeholder="가입한 이메일 주소"
                    )

                    reset_submitted = (
                        st.form_submit_button(
                            "재설정 메일 보내기",
                            use_container_width=True,
                            type="primary"
                        )
                    )

                if reset_submitted:

                    if not reset_email.strip():

                        st.warning(
                            "이메일 주소를 입력하세요."
                        )

                    else:

                        try:

                            with st.spinner("메일 발송 중..."):

                                reset_password(reset_email)

                            st.success(
                                "등록된 계정이라면 "
                                "비밀번호 재설정 메일이 "
                                "발송됩니다."
                            )

                            st.info(
                                "메일이 보이지 않는다면 "
                                "스팸메일함도 확인하세요."
                            )

                        except Exception as e:

                            st.error(
                                "재설정 요청에 실패했습니다. "
                                "잠시 후 다시 시도하세요."
                            )

                            st.caption(
                                f"오류 유형: {type(e).__name__}"
                            )

            st.divider()

            st.caption(
                "Firebase Authentication · Authorized Access"
            )

    st.markdown("""
    <div style="
        text-align:center;
        color:#91A8BD;
        font-size:12px;
        margin-top:20px;
    ">
        Educational PACS · 2026 NeuroScope
        <br>
        실제 임상 진단을 목적으로 하지 않습니다.
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 로그인 여부 확인
# ==========================================

def require_login():

    token = st.session_state.get("id_token")

    if token:

        try:
            return verify_user(token)

        except Exception:

            st.session_state.clear()

            st.warning(
                "로그인 세션이 만료되었거나 "
                "인증을 확인할 수 없습니다."
            )

    show_login()

    st.stop()


# ==========================================
# 사용자 정보 및 로그아웃
# ==========================================

def show_account(user):

    with st.sidebar:

        st.divider()

        st.caption("ACCOUNT")

        name = user.get("name") or "NeuroScope 사용자"

        role = user.get("role")

        role_name = ROLE_NAMES.get(
            role,
            "권한 미설정"
        )

        st.markdown("**로그인된 사용자**")

        st.text(name)

        st.caption(user.get("email", ""))

        st.markdown(f"**사용자 역할: {role_name}**")

        if st.button(
            "로그아웃",
            width="stretch"
        ):

            st.session_state.clear()

            st.rerun()