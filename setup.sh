#!/usr/bin/env bash
# Epsilon one-time setup and first start. Safe to re-run.
#
#   ./setup.sh                    interactive
#   ./setup.sh --non-interactive  accept every default
#   ./setup.sh --no-start         set up, but don't start the server
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

INTERACTIVE=1
START=1
for arg in "$@"; do
  case "$arg" in
    --non-interactive|-y) INTERACTIVE=0 ;;
    --no-start) START=0 ;;
    -h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done
[[ -t 0 ]] || INTERACTIVE=0

ENV_FILE="$DIR/.env"
VENV="$DIR/.venv"
SERVICE=epsilon
UNIT_FILE="/etc/systemd/system/${SERVICE}.service"

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
step() { printf '\n\033[1;34m==>\033[0m \033[1m%s\033[0m\n' "$*"; }
ok() { printf '    \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '    \033[33m!\033[0m %s\n' "$*"; }
fail() { printf '\n\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
step "1/9  Checking Python"
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || fail "python3 not found. Install it with:
    sudo apt update && sudo apt install -y python3 python3-venv"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || fail "Python 3.10 or newer is needed (found $("$PY" -V 2>&1)). On Raspberry Pi OS Bookworm:
    sudo apt update && sudo apt install -y python3 python3-venv"
PYVER="$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
ok "Python $PYVER"

venv_ok() { [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c 'import sys' >/dev/null 2>&1 && [[ -x "$VENV/bin/pip" ]]; }
if ! venv_ok; then
  tmp="$(mktemp -d)"
  if ! "$PY" -m venv "$tmp/v" >/dev/null 2>&1; then
    rm -rf "$tmp"
    fail "The Python venv module isn't available. Install it with:
    sudo apt update && sudo apt install -y python3-venv python${PYVER}-venv"
  fi
  rm -rf "$tmp"
fi
ok "venv module available"

# ---------------------------------------------------------------------------
step "2/9  Creating .venv and installing requirements"
if ! venv_ok; then
  rm -rf "$VENV"
  "$PY" -m venv "$VENV"
  ok "created .venv"
else
  ok ".venv already exists"
fi
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check --upgrade pip
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check -r requirements.txt
ok "requirements installed"

# ---------------------------------------------------------------------------
step "3/9  Building .env"

gen_secret() { "$VENV/bin/python" -c 'import secrets; print(secrets.token_hex(32))'; }
gen_invite() {
  "$VENV/bin/python" -c '
import secrets
abc = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I
part = lambda: "".join(secrets.choice(abc) for _ in range(4))
print(f"EPSILON-{part()}-{part()}")'
}
port_free() {
  "$VENV/bin/python" - "$1" <<'PY'
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("0.0.0.0", int(sys.argv[1])))
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}
# Ask for a value showing the default; Enter accepts it. Prints the answer.
ask() {
  local name="$1" default="$2" note="$3" answer
  if [[ $INTERACTIVE -eq 1 ]]; then
    printf '    %s\n' "$note" >&2
    read -r -p "    $name [$default]: " answer </dev/tty
    echo "${answer:-$default}"
  else
    echo "$default"
  fi
}
valid_value() { [[ -n "$1" && "$1" != *[[:space:]]* && "$1" != *[\"\'\\\$\`#]* ]]; }

if [[ -f "$ENV_FILE" ]]; then
  ok ".env already exists, keeping it"
else
  SECRET_KEY="$(gen_secret)"
  INVITE_CODE="$(gen_invite)"
  PORT=8765
  DB_PATH=./data/epsilon.db
  GAME_SPEED=1.0
  if ! port_free "$PORT"; then
    for p in $(seq 8766 8799); do port_free "$p" && { warn "Port 8765 is in use; suggesting $p."; PORT=$p; break; }; done
  fi

  while :; do
    v="$(ask SECRET_KEY "$SECRET_KEY" "Signs session cookies. Press Enter to use the generated key.")"
    valid_value "$v" && [[ ${#v} -ge 32 ]] && { SECRET_KEY="$v"; break; }
    warn "Use at least 32 characters, no spaces or quotes."
  done
  while :; do
    v="$(ask INVITE_CODE "$INVITE_CODE" "Friends need this code to sign up. Press Enter or type your own.")"
    valid_value "$v" && [[ ${#v} -ge 6 ]] && { INVITE_CODE="$v"; break; }
    warn "Use at least 6 characters, no spaces or quotes."
  done
  while :; do
    v="$(ask PORT "$PORT" "Port to listen on (fivepi already uses 8888, 8080 and 8443).")"
    if [[ "$v" =~ ^[0-9]+$ ]] && ((v >= 1024 && v <= 65535)); then
      if port_free "$v"; then PORT="$v"; break; fi
      warn "Port $v is already in use."
      [[ $INTERACTIVE -eq 1 ]] || fail "Port $v is in use and no free port was found. Set PORT in .env."
    else
      warn "Enter a number from 1024 to 65535."
    fi
  done
  while :; do
    v="$(ask DB_PATH "$DB_PATH" "SQLite database file (relative to this folder, or absolute).")"
    valid_value "$v" && { DB_PATH="$v"; break; }
    warn "No spaces or quotes, please."
  done
  while :; do
    v="$(ask GAME_SPEED "$GAME_SPEED" "Game speed multiplier. Leave at 1.0 unless you're testing pacing.")"
    "$VENV/bin/python" -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "$v" 2>/dev/null && { GAME_SPEED="$v"; break; }
    warn "Enter a number greater than 0."
  done

  (
    umask 077
    cat >"$ENV_FILE" <<EOF
# Epsilon settings, written by setup.sh. Keep this file private.
SECRET_KEY=$SECRET_KEY
INVITE_CODE=$INVITE_CODE
PORT=$PORT
DB_PATH=$DB_PATH
GAME_SPEED=$GAME_SPEED
EOF
  )
  ok "wrote .env"
fi
chmod 600 "$ENV_FILE"

set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a
PORT="${PORT:-8765}"

# ---------------------------------------------------------------------------
step "4/9  Your settings"
echo
echo "    ┌──────────────────────────────────────────────────────────────────────────────"
printf '    │ %-12s %s\n' "SECRET_KEY" "$SECRET_KEY"
printf '    │ %-12s \033[1;32m%s\033[0m   <- share this with friends\n' "INVITE_CODE" "$INVITE_CODE"
printf '    │ %-12s %s\n' "PORT" "$PORT"
printf '    │ %-12s %s\n' "DB_PATH" "${DB_PATH:-./data/epsilon.db}"
printf '    │ %-12s %s\n' "GAME_SPEED" "${GAME_SPEED:-1.0}"
echo "    └──────────────────────────────────────────────────────────────────────────────"
echo "    Stored in $ENV_FILE (mode 600, ignored by git). Edit it and run ./run.sh restart to change them."

# ---------------------------------------------------------------------------
step "5/9  Creating the database"
mkdir -p "$DIR/data"
"$VENV/bin/python" -m app.cli init-db | sed 's/^/    /'

# ---------------------------------------------------------------------------
LOCAL_URL="http://localhost:$PORT"
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
PUBLIC_URL=""
MODE=""

if [[ $START -eq 1 ]]; then
  step "6/9  Starting the server"

  can_sudo() {
    [[ $EUID -eq 0 ]] && return 0
    command -v sudo >/dev/null 2>&1 || return 1
    sudo -n true 2>/dev/null && return 0
    if [[ $INTERACTIVE -eq 1 ]]; then
      echo "    Installing a systemd service needs sudo."
      sudo -v && return 0
    fi
    return 1
  }
  as_root() { if [[ $EUID -eq 0 ]]; then "$@"; else sudo "$@"; fi; }

  if [[ -d /run/systemd/system ]] && command -v systemctl >/dev/null 2>&1 && can_sudo; then
    MODE=systemd
    RUN_USER="$(id -un)"
    unit="$(mktemp)"
    cat >"$unit" <<EOF
[Unit]
Description=Epsilon idle game
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$RUN_USER
WorkingDirectory=$DIR
EnvironmentFile=$ENV_FILE
ExecStart=$VENV/bin/gunicorn --config $DIR/gunicorn.conf.py wsgi:app
Restart=on-failure
RestartSec=3
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF
    # A server started earlier without systemd would hold the port.
    if [[ -f "$DIR/data/epsilon.pid" ]] && kill -0 "$(cat "$DIR/data/epsilon.pid")" 2>/dev/null; then
      warn "Stopping the background (nohup) server first."
      ./run.sh stop >/dev/null || true
    fi
    if [[ -f "$UNIT_FILE" ]] && cmp -s "$unit" "$UNIT_FILE"; then
      ok "$SERVICE.service already installed"
    else
      as_root install -m 644 "$unit" "$UNIT_FILE"
      as_root systemctl daemon-reload
      ok "installed $UNIT_FILE"
    fi
    rm -f "$unit"
    as_root systemctl enable --quiet "$SERVICE"
    as_root systemctl restart "$SERVICE"
    ok "$SERVICE.service enabled and (re)started; it will start on boot"
  else
    MODE=nohup
    warn "systemd or sudo not available; running in the background with nohup instead."
    warn "It won't start on boot. Run ./run.sh start after a reboot."
    ./run.sh restart | sed 's/^/    /'
  fi

  # -------------------------------------------------------------------------
  step "7/9  Checking /health"
  if ./run.sh wait-healthy 15; then
    ok "server is up at $LOCAL_URL"
  else
    warn "The server didn't answer /health within 15 seconds. Last log lines:"
    ./run.sh logs 2>&1 | tail -n 25 | sed 's/^/      /'
    fail "Startup failed. Fix the error above and re-run ./setup.sh."
  fi

  # -------------------------------------------------------------------------
  step "8/9  Tailscale Funnel"
  funnel_url() {
    tailscale status --json 2>/dev/null | "$VENV/bin/python" -c \
      'import json,sys; d=json.load(sys.stdin); n=d.get("Self",{}).get("DNSName","").rstrip("."); print(f"https://{n}" if n else "")' \
      2>/dev/null || true
  }
  if command -v tailscale >/dev/null 2>&1; then
    if tailscale funnel status 2>/dev/null | grep -qE "(127\.0\.0\.1|localhost):$PORT\b"; then
      PUBLIC_URL="$(funnel_url)"
      ok "Funnel already forwards to port $PORT${PUBLIC_URL:+: $PUBLIC_URL}"
    else
      answer=n
      if [[ $INTERACTIVE -eq 1 ]]; then
        read -r -p "    Expose publicly with Tailscale Funnel? [y/N] " answer </dev/tty || answer=n
      fi
      if [[ "$answer" =~ ^[Yy]([Ee][Ss])?$ ]]; then
        if tailscale funnel --bg "$PORT" || { warn "Retrying with sudo"; sudo tailscale funnel --bg "$PORT"; }; then
          PUBLIC_URL="$(funnel_url)"
          ok "Funnel on${PUBLIC_URL:+: $PUBLIC_URL}"
        else
          warn "Funnel failed (it may need enabling in the Tailscale admin console). Try later with:"
          echo "      sudo tailscale funnel --bg $PORT"
        fi
      else
        echo "    Not exposed. To expose it later:"
        echo "      sudo tailscale funnel --bg $PORT"
      fi
    fi
  else
    echo "    Tailscale isn't installed; skipping. The server is only reachable on your network."
  fi
else
  step "6-8/9  Skipping start (--no-start)"
fi

# ---------------------------------------------------------------------------
step "9/9  Done"
echo
bold "    Epsilon"
echo "    Local URL:    $LOCAL_URL${LAN_IP:+   (on your network: http://$LAN_IP:$PORT)}"
[[ -n "$PUBLIC_URL" ]] && echo "    Public URL:   $PUBLIC_URL"
printf '    Invite code:  \033[1;32m%s\033[0m\n' "$INVITE_CODE"
[[ -n "$MODE" ]] && echo "    Running via:  $MODE"
echo
echo "    ./run.sh status     is it running?"
echo "    ./run.sh start      start  (stop / restart work the same way)"
echo "    ./run.sh logs -f    follow the log"
echo "    ./run.sh reset-password <user>"
if [[ $START -eq 0 ]]; then echo; echo "    Not started (--no-start). Run ./run.sh start when ready."; fi
echo
