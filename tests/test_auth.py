import pytest

import firebase_service

from firebase_service import require_role


@pytest.mark.parametrize(
    "role",
    ["registrar", "reviewer", "manager"]
)
def test_valid_role(role):

    user = {
        "uid": "test_user",
        "role": role
    }

    require_role(user, role)


@pytest.mark.parametrize(
    "role",
    ["reviewer", "manager"]
)
def test_registration_permission_denied(role):

    user = {
        "uid": "test_user",
        "role": role
    }

    with pytest.raises(PermissionError):

        require_role(user, "registrar")


def test_manager_permission():

    user = {
        "uid": "test_manager",
        "role": "manager"
    }

    require_role(user, "manager")


@pytest.mark.parametrize(
    "role",
    ["registrar", "reviewer"]
)
def test_manager_permission_denied(role):

    user = {
        "uid": "test_user",
        "role": role
    }

    with pytest.raises(PermissionError):

        require_role(user, "manager")


@pytest.mark.parametrize(
    "role",
    [None, "unknown", "student", "instructor"]
)
def test_invalid_role_denied(role):

    user = {
        "uid": "test_user",
        "role": role
    }

    with pytest.raises(PermissionError):

        require_role(
            user,
            "registrar",
            "reviewer",
            "manager"
        )


def mock_firebase(monkeypatch, claims):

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


@pytest.mark.parametrize(
    "role",
    ["registrar", "reviewer", "manager"]
)
def test_verify_user_role(monkeypatch, role):

    mock_firebase(
        monkeypatch,
        {
            "neuroscope_access": True,
            "role": role
        }
    )

    user = firebase_service.verify_user(
        "fake_token"
    )

    assert user["role"] == role


@pytest.mark.parametrize(
    "role",
    [None, "student", "instructor", "unknown"]
)
def test_verify_invalid_role(monkeypatch, role):

    mock_firebase(
        monkeypatch,
        {
            "neuroscope_access": True,
            "role": role
        }
    )

    with pytest.raises(PermissionError):

        firebase_service.verify_user(
            "fake_token"
        )


def test_unauthorized_user(monkeypatch):

    mock_firebase(
        monkeypatch,
        {
            "neuroscope_access": False,
            "role": "manager"
        }
    )

    with pytest.raises(PermissionError):

        firebase_service.verify_user(
            "fake_token"
        )