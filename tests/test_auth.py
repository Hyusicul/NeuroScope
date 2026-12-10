import pytest

import firebase_service

from firebase_service import require_role


def test_instructor_permission():

    user = {
        "uid": "test_instructor",
        "role": "instructor"
    }

    require_role(user, "instructor")


def test_student_permission_denied():

    user = {
        "uid": "test_student",
        "role": "student"
    }

    with pytest.raises(PermissionError):

        require_role(user, "instructor")


def test_student_read_permission():

    user = {
        "uid": "test_student",
        "role": "student"
    }

    require_role(
        user,
        "student",
        "instructor"
    )


def test_missing_role_denied():

    user = {
        "uid": "unknown_user"
    }

    with pytest.raises(PermissionError):

        require_role(user, "instructor")


@pytest.mark.parametrize(
    "claims, expected_role",
    [
        (
            {"neuroscope_access": True},
            "student"
        ),
        (
            {
                "neuroscope_access": True,
                "role": "instructor"
            },
            "instructor"
        )
    ]
)
def test_verify_user_role(
    monkeypatch,
    claims,
    expected_role
):

    monkeypatch.setattr(
        firebase_service,
        "initialize_firebase",
        lambda: None
    )

    monkeypatch.setattr(
        firebase_service.st,
        "secrets",
        {
            "firebase": {
                "allowed_uids": []
            }
        }
    )

    monkeypatch.setattr(
        firebase_service.auth,
        "verify_id_token",
        lambda *args, **kwargs: {
            "uid": "test_user",
            **claims
        }
    )

    user = firebase_service.verify_user(
        "fake_token"
    )

    assert user["role"] == expected_role