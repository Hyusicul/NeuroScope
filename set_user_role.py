import argparse
import tomllib
from pathlib import Path

import firebase_admin
from firebase_admin import credentials, auth


ROOT = Path(__file__).resolve().parent

VALID_ROLES = (
    "registrar",
    "reviewer",
    "manager"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "identifier",
        help="Firebase UID 또는 이메일"
    )

    parser.add_argument(
        "role",
        choices=VALID_ROLES
    )

    args = parser.parse_args()

    key_path = ROOT / "serviceAccountKey.json"

    secrets_path = (
        ROOT / ".streamlit" / "secrets.toml"
    )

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

    if "@" in args.identifier:

        user = auth.get_user_by_email(
            args.identifier,
            app=app
        )

    else:

        user = auth.get_user(
            args.identifier,
            app=app
        )

    claims = dict(user.custom_claims or {})

    claims["neuroscope_access"] = True

    claims["role"] = args.role

    auth.set_custom_user_claims(
        user.uid,
        claims,
        app=app
    )

    auth.revoke_refresh_tokens(
        user.uid,
        app=app
    )

    print("=" * 40)
    print("사용자 권한 변경 완료")
    print(f"UID: {user.uid}")
    print(f"이메일: {user.email}")
    print(f"역할: {args.role}")
    print("=" * 40)


if __name__ == "__main__":
    main()