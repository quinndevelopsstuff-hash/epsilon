#!/usr/bin/env bash
# Epsilon server control: ./run.sh start|stop|restart|status|logs [-f]|reset-password <user>
#
# Works in two modes, picked automatically:
#   systemd - if /etc/systemd/system/epsilon.service exists (installed by setup.sh)
#   nohup   - otherwise: a background gunicorn with a PID file and log in data/
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

SERVICE=epsilon
UNIT_FILE="/etc/systemd/system/${SERVICE}.service"
DATA_DIR="$DIR/data"
PID_FILE="$DATA_DIR/epsilon.pid"
LOG_FILE="$DATA_DIR/epsilon.log"
VENV="$DIR/.venv"

die() { echo "Error: $*" >&2; exit 1; }

load_env() {
  [[ -f "$DIR/.env" ]] || die ".env not found. Run ./setup.sh first."
  set -a
  # shellcheck disable=SC1091
  . "$DIR/.env"
  set +a
  PORT="${PORT:-8765}"
}

mode() {
  if [[ -f "$UNIT_FILE" ]] && command -v systemctl >/dev/null 2>&1; then echo systemd; else echo nohup; fi
}

as_root() {
  if [[ $EUID -eq 0 ]]; then "$@"; else sudo "$@"; fi
}

nohup_pid() {
  [[ -f "$PID_FILE" ]] || return 1
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null)"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && { echo "$pid"; return 0; }
  return 1
}

health() {
  "$VENV/bin/python" - "$PORT" <<'PY' 2>/dev/null
import sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=2) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
}

wait_healthy() {
  local secs="${1:-15}" i
  for ((i = 0; i < secs * 2; i++)); do
    health && return 0
    sleep 0.5
  done
  return 1
}

start() {
  load_env
  [[ -x "$VENV/bin/gunicorn" ]] || die "virtualenv missing. Run ./setup.sh first."
  mkdir -p "$DATA_DIR"
  if [[ "$(mode)" == systemd ]]; then
    as_root systemctl start "$SERVICE"
    echo "Started ($SERVICE.service)."
  else
    if pid="$(nohup_pid)"; then
      echo "Already running (PID $pid)."
      return 0
    fi
    rm -f "$PID_FILE"
    nohup "$VENV/bin/gunicorn" --config "$DIR/gunicorn.conf.py" --pid "$PID_FILE" wsgi:app \
      >>"$LOG_FILE" 2>&1 </dev/null &
    disown || true
    # gunicorn writes the PID file once it has started.
    for _ in $(seq 1 20); do [[ -s "$PID_FILE" ]] && break; sleep 0.25; done
    if pid="$(nohup_pid)"; then echo "Started (PID $pid, log: data/epsilon.log)."; else
      echo "The server didn't start. Last log lines:" >&2; tail -n 20 "$LOG_FILE" >&2 || true; return 1
    fi
  fi
}

stop() {
  if [[ "$(mode)" == systemd ]]; then
    as_root systemctl stop "$SERVICE"
    echo "Stopped ($SERVICE.service)."
  fi
  # Also stop a nohup server if one is running (e.g. left over from before systemd was set up).
  if pid="$(nohup_pid)"; then
    kill -TERM "$pid"
    for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
    if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
    rm -f "$PID_FILE"
    echo "Stopped (PID $pid)."
  elif [[ "$(mode)" == nohup ]]; then
    rm -f "$PID_FILE"
    echo "Not running."
  fi
}

restart() {
  if [[ "$(mode)" == systemd ]]; then
    load_env
    if pid="$(nohup_pid)"; then stop; fi
    as_root systemctl restart "$SERVICE"
    echo "Restarted ($SERVICE.service)."
  else
    stop
    start
  fi
}

status() {
  load_env
  local m running=1
  m="$(mode)"
  echo "Mode: $m"
  if [[ "$m" == systemd ]]; then
    systemctl is-active --quiet "$SERVICE" && running=0
    systemctl status "$SERVICE" --no-pager --lines=0 2>/dev/null | sed -n '1,4p' || true
  else
    if pid="$(nohup_pid)"; then echo "Process: running (PID $pid)"; running=0; else echo "Process: not running"; fi
  fi
  if health; then echo "Health:  OK (http://127.0.0.1:$PORT/health)"; else echo "Health:  not responding on port $PORT"; fi
  return $running
}

logs() {
  local follow=()
  [[ "${1:-}" == "-f" || "${1:-}" == "--follow" ]] && follow=(-f)
  if [[ "$(mode)" == systemd ]]; then
    journalctl -u "$SERVICE" -n 100 --no-pager "${follow[@]}" 2>/dev/null \
      || as_root journalctl -u "$SERVICE" -n 100 --no-pager "${follow[@]}"
  else
    [[ -f "$LOG_FILE" ]] || die "No log yet ($LOG_FILE)."
    tail -n 100 "${follow[@]}" "$LOG_FILE"
  fi
}

reset_password() {
  [[ -n "${1:-}" ]] || die "usage: ./run.sh reset-password <username>"
  load_env
  "$VENV/bin/python" -m app.cli reset-password "$1"
}

usage() {
  cat <<EOF
Usage: ./run.sh <command>

  start                     start the server in the background
  stop                      stop it
  restart                   restart it (e.g. after git pull)
  status                    show whether it is running and healthy
  logs [-f]                 show the last 100 log lines (-f to follow)
  reset-password <user>     set a new password for a player
  health                    exit 0 if /health answers 200
EOF
}

cmd="${1:-}"
shift || true
case "$cmd" in
  start) start ;;
  stop) stop ;;
  restart) restart ;;
  status) status ;;
  logs) logs "$@" ;;
  reset-password) reset_password "$@" ;;
  health) load_env; health ;;
  wait-healthy) load_env; wait_healthy "${1:-15}" ;;
  mode) mode ;;
  -h|--help|help|"") usage ;;
  *) usage; exit 1 ;;
esac
