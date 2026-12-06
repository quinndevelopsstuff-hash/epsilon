from .conftest import INVITE, csrf_from, login, logout, signup


def test_signup_wrong_invite_fails(client):
    r = signup(client, invite="WRONG-CODE")
    assert r.status_code == 400
    assert "invite code" in r.get_data(as_text=True)
    assert client.get("/api/state").status_code == 401


def test_signup_invite_is_case_insensitive(client):
    assert signup(client, invite=INVITE.lower()).status_code == 302


def test_signup_validation(client):
    assert signup(client, username="ab").status_code == 400
    assert signup(client, username="bad name").status_code == 400
    assert signup(client, username="x" * 21).status_code == 400
    assert signup(client, password="short").status_code == 400


def test_signup_and_play(client):
    r = signup(client)
    assert r.status_code == 302
    state = client.get("/api/state").get_json()
    assert state["username"] == "alice"
    assert state["bankroll"] == 100.0 and state["spins"] == 0
    assert len(state["agents"]) == 1
    assert state["agents"][0]["epsilon"] == 0.50 and len(state["agents"][0]["machines"]) == 5


def test_username_unique_ignoring_case(client):
    signup(client, username="Alice")
    logout(client)
    r = signup(client, username="aLiCe")
    assert r.status_code == 400 and "taken" in r.get_data(as_text=True)


def test_password_is_hashed_with_scrypt(app, client):
    from app import db
    signup(client, password="password123")
    row = db.connect(app.config["DB_PATH"]).execute("SELECT password_hash FROM players").fetchone()
    assert row[0].startswith("scrypt:") and "password123" not in row[0]


def test_login_logout(client):
    signup(client)
    logout(client)
    assert client.get("/").status_code == 302
    assert login(client).status_code == 302
    assert client.get("/").status_code == 200


def test_generic_login_error(client):
    signup(client)
    logout(client)
    wrong_pw = login(client, password="nope-nope-nope")
    no_user = login(client, username="nobody")
    assert wrong_pw.status_code == no_user.status_code == 401
    for r in (wrong_pw, no_user):
        assert "Wrong username or password." in r.get_data(as_text=True)


def test_login_locks_out_after_five_failures(client):
    signup(client)
    logout(client)
    for _ in range(5):
        assert login(client, password="wrong-password").status_code == 401
    # Even the right password is refused during the lockout.
    r = login(client)
    assert r.status_code == 429 and "Too many failed attempts" in r.get_data(as_text=True)
    # Another username from the same IP is unaffected.
    assert login(client, username="someone_else").status_code == 401


def test_success_clears_failed_attempts(client):
    signup(client)
    logout(client)
    for _ in range(4):
        login(client, password="wrong-password")
    assert login(client).status_code == 302
    logout(client)
    for _ in range(4):
        assert login(client, password="wrong-password").status_code == 401


def test_signup_rate_limit(client):
    for i in range(10):
        signup(client, username=f"u{i}", invite="WRONG")
    assert signup(client, username="late").status_code == 429


def test_post_without_csrf_is_rejected(client):
    assert client.post("/login", data={"username": "a", "password": "b"}).status_code == 400
    assert client.post("/signup", data={"username": "abc", "password": "password123",
                                        "invite_code": INVITE}).status_code == 400
    signup(client)
    assert client.post("/logout").status_code == 400
    assert client.post("/api/reset", headers={"X-CSRF-Token": "bogus"}).status_code == 400


def test_open_redirect_blocked(client):
    signup(client)
    logout(client)
    token = csrf_from(client)
    r = client.post("/login", data={"username": "alice", "password": "password123",
                                    "csrf_token": token, "next": "//evil.example"})
    assert r.headers["Location"] == "/"


def test_password_reset_cli_signs_out_sessions(app, client, monkeypatch):
    from app import cli, db
    signup(client)
    monkeypatch.setenv("DB_PATH", str(app.config["DB_PATH"]))
    monkeypatch.setenv("SECRET_KEY", "x" * 64)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "brand-new-pass")
    assert cli.main(["reset-password", "ALICE"]) == 0
    assert client.get("/api/state").status_code == 401  # old session invalidated
    assert login(client, password="brand-new-pass").status_code == 302
    assert db.connect(app.config["DB_PATH"]).execute("SELECT auth_version FROM players").fetchone()[0] == 2
