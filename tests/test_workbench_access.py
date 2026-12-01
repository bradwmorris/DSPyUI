import pytest
from fastapi.testclient import TestClient

from workbench.access import create_site


ACCESS_CODE = "test-workbench-code"
SIGNING_KEY = "test-workbench-signing-key-of-sufficient-length"


@pytest.fixture
def client():
    with TestClient(
        create_site(access_code=ACCESS_CODE, signing_key=SIGNING_KEY, secure_cookies=True),
        base_url="https://workbench.test",
    ) as client:
        yield client


def sign_in(client):
    response = client.post("/api/session", json={"code": ACCESS_CODE})
    assert response.status_code == 200
    assert response.json() == {"authenticated": True}
    return response


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/catalog"),
        ("get", "/api/datasets/intent"),
        ("post", "/api/compile"),
        ("get", "/api/jobs/test-id"),
        ("post", "/api/predict"),
        ("post", "/api/programs/import"),
    ],
)
def test_live_api_requires_a_session(client, method, path):
    assert client.request(method, path).status_code == 401


def test_walkthrough_and_session_status_are_public(client):
    assert client.get("/").status_code == 200
    session = client.get("/api/session")
    assert session.status_code == 200
    assert session.json() == {"authenticated": False}


def test_sign_in_rejects_wrong_code_and_sign_out_revokes_browser_access(client):
    wrong_code = client.post("/api/session", json={"code": "definitely-wrong"})
    assert wrong_code.status_code == 401
    assert not client.cookies

    cookie = sign_in(client).headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "secure" in cookie
    assert "samesite=" in cookie
    assert ACCESS_CODE not in cookie
    assert client.get("/api/session").json() == {"authenticated": True}
    assert client.get("/api/catalog").status_code == 200

    assert client.delete("/api/session").json() == {"authenticated": False}
    assert client.get("/api/catalog").status_code == 401


def test_cross_origin_write_is_rejected_for_signed_in_browser(client):
    sign_in(client)
    response = client.post("/api/compile", headers={"Origin": "https://other.test"}, json={})
    assert response.status_code == 403
    assert client.get("/api/session").json() == {"authenticated": True}
