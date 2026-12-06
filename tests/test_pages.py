from app import db

from .conftest import logout, signup


def test_pages_require_login(client):
    assert client.get("/").status_code == 302
    assert client.get("/leaderboard").status_code == 302
    assert client.get("/api/state").status_code == 401


def test_security_headers_and_cookie_flags(client):
    r = client.get("/login")
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    cookie = r.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Secure" not in cookie


def test_secure_cookie_behind_https_proxy(client):
    r = client.get("/login", headers={"X-Forwarded-Proto": "https"}, environ_base={"REMOTE_ADDR": "127.0.0.1"})
    assert "Secure" in r.headers["Set-Cookie"]


def test_forwarded_headers_ignored_from_non_local_clients(client):
    r = client.get("/login", headers={"X-Forwarded-Proto": "https"}, environ_base={"REMOTE_ADDR": "192.168.1.50"})
    assert "Secure" not in r.headers["Set-Cookie"]


def test_game_page_renders(client):
    signup(client)
    html = client.get("/").get_data(as_text=True)
    assert 'id="bankroll"' in html and 'id="curve"' in html and "game.js" in html
    assert 'name="viewport"' in html


def test_leaderboard_sorted_by_lifetime_profit(app, client):
    for name in ("alice", "bob", "carol"):
        signup(client, username=name)
        logout(client)
    conn = db.connect(app.config["DB_PATH"])
    for name, profit in (("alice", -500), ("bob", 1234), ("carol", 0)):
        conn.execute("UPDATE players SET lifetime_profit_cents = ? WHERE username = ?", (profit, name))
    signup(client, username="dave")
    html = client.get("/leaderboard").get_data(as_text=True)
    html = html[html.index("<tbody>"):]
    order = [html.index(n) for n in ("bob", "carol", "dave", "alice")]
    assert order == sorted(order)
    assert "$12.34" in html and "-$5.00" in html


def test_health_without_ticker_is_503(client):
    assert client.get("/health").status_code == 503
