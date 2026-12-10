import argparse
import tomllib
from pathlib import Path

import firebase_admin
from firebase_admin import credentials, auth


ROOT = Path(__file__).resolve().parent


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("uid")

    parser.add_argument(
        "role",
        choices=["student", "instructor"]
    )

    args = parser.parse_args()

    key_path = ROOT / "serviceAccountKey.json"

    secrets_path = ROOT / ".streamlit" / "secrets.toml"

    with secrets_path.open("rb") as f:
        config = tomllib.load(f)

    project_id = config["firebase"]["project_id"]

    cred = credentials.Certificate(str(key_path))

    if cred.project_id != project_id:
        raise ValueError("Firebase 프로젝트 ID 불일치")

    app = firebase_admin.initialize_app(
        cred,
        {"projectId": project_id}
    )

    user = auth.get_user(args.uid, app=app)

    # 기존 권한 정보 유지
    claims = dict(user.custom_claims or {})

    claims["neuroscope_access"] = True
    claims["role"] = args.role

    auth.set_custom_user_claims(
        args.uid,
        claims,
        app=app
    )

    # 기존 로그인 세션 갱신 유도
    auth.revoke_refresh_tokens(
        args.uid,
        app=app
    )

    print("사용자 권한 변경 완료")
    print(f"UID: {args.uid}")
    print(f"이메일: {user.email}")
    print(f"역할: {args.role}")


if __name__ == "__main__":
    main()