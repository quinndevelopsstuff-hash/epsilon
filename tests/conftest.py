import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
from app.config import Settings  # noqa: E402

INVITE = "EPSILON-TEST-CODE"


@pytest.fixture
def app(tmp_path):
    settings = Settings(secret_key="x" * 64, invite_code=INVITE, db_path=tmp_path / "test.db")
    app = create_app(settings, start_ticker=False, test_config={"TESTING": True})
    yield app


@pytest.fixture
def client(app):
    return app.test_client()


def csrf_from(client, path="/login"):
    html = client.get(path).get_data(as_text=True)
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)


def signup(client, username="alice", password="password123", invite=INVITE):
    token = csrf_from(client, "/signup")
    return client.post("/signup", data={"username": username, "password": password,
                                        "invite_code": invite, "csrf_token": token})


def login(client, username="alice", password="password123"):
    token = csrf_from(client, "/login")
    return client.post("/login", data={"username": username, "password": password, "csrf_token": token})


def logout(client):
    token = csrf_from(client, "/leaderboard")
    return client.post("/logout", data={"csrf_token": token})
