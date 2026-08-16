#!/usr/bin/env bash
# ============================================================================
#  run.sh — Agent de jurisprudence (fiqh) arabe/français : démarrage & arrêt
#
#  Usage :
#    ./run.sh             démarre Ollama + Flask si besoin, affiche l'état,
#                         puis suit les logs du serveur (Ctrl+C pour sortir)
#    ./run.sh --status    affiche l'état des deux services
#    ./run.sh --stop      arrête Flask puis Ollama
#    ./run.sh --restart   arrête puis redémarre les deux services
#    ./run.sh --logs      suit les logs Flask sans redémarrer quoi que ce soit
#
#  Après démarrage, ouvrez http://127.0.0.1:5055 dans votre navigateur.
# ============================================================================
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"

# --- Configuration ----------------------------------------------------------
PORT_FLASK=5055
PORT_OLLAMA=11434
OLLAMA_BIN="$WORKSPACE_DIR/ollama/bin/ollama"
OLLAMA_MODELS="$WORKSPACE_DIR/ollama/models"
VENV_PY="$WORKSPACE_DIR/.venv/bin/python"
SRC_DIR="$SCRIPT_DIR/src"
OLLAMA_LOG="$WORKSPACE_DIR/ollama-server.log"
FLASK_LOG="$WORKSPACE_DIR/flask_server.log"
OLLAMA_PID_FILE="$WORKSPACE_DIR/ollama.pid"
FLASK_PID_FILE="$WORKSPACE_DIR/flask.pid"

# --- Utilitaires ------------------------------------------------------------
say()  { printf '\033[1;34m[fiqh]\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m[OK]\033[0m   %s\n' "$*"; }
warn() { printf '\033[1;33m[!!]\033[0m  %s\n' "$*"; }

is_port_open() { curl -s -m 2 -o /dev/null "http://127.0.0.1:$1/" && return 0 || return 1; }

# --- Ollama -----------------------------------------------------------------
start_ollama() {
  if is_port_open "$PORT_OLLAMA"; then
    ok "Ollama déjà actif sur http://127.0.0.1:$PORT_OLLAMA"
    return 0
  fi
  if [ ! -x "$OLLAMA_BIN" ]; then
    warn "Binaire Ollama introuvable : $OLLAMA_BIN"
    return 1
  fi
  say "Démarrage d'Ollama (modèles : $OLLAMA_MODELS)…"
  nohup env OLLAMA_MODELS="$OLLAMA_MODELS" OLLAMA_HOST="127.0.0.1:$PORT_OLLAMA" \
    "$OLLAMA_BIN" serve >>"$OLLAMA_LOG" 2>&1 &
  echo $! > "$OLLAMA_PID_FILE"
  for _ in $(seq 1 15); do
    sleep 2
    if is_port_open "$PORT_OLLAMA"; then
      ok "Ollama démarré (pid $(cat "$OLLAMA_PID_FILE"), port $PORT_OLLAMA)"
      return 0
    fi
  done
  warn "Ollama ne répond pas après 30 s — voir $OLLAMA_LOG"
  return 1
}

# --- Flask ------------------------------------------------------------------
start_flask() {
  if is_port_open "$PORT_FLASK"; then
    ok "Serveur Flask déjà actif sur http://127.0.0.1:$PORT_FLASK"
    return 0
  fi
  if [ ! -x "$VENV_PY" ]; then
    warn "Python du venv introuvable : $VENV_PY"
    return 1
  fi
  say "Démarrage du serveur Flask (port $PORT_FLASK)…"
  cd "$SCRIPT_DIR" || return 1
  nohup "$VENV_PY" -c "import sys; sys.path.insert(0,'src'); from web_app import app; app.run(host='127.0.0.1', port=$PORT_FLASK, threaded=True)" \
    >>"$FLASK_LOG" 2>&1 &
  echo $! > "$FLASK_PID_FILE"
  for _ in $(seq 1 15); do
    sleep 1
    if is_port_open "$PORT_FLASK"; then
      ok "Flask démarré (pid $(cat "$FLASK_PID_FILE"))"
      return 0
    fi
  done
  warn "Flask ne répond pas après 15 s — voir $FLASK_LOG"
  return 1
}

# --- Arrêt ------------------------------------------------------------------
stop_flask() {
  if [ -f "$FLASK_PID_FILE" ] && kill -0 "$(cat "$FLASK_PID_FILE")" 2>/dev/null; then
    kill "$(cat "$FLASK_PID_FILE")" 2>/dev/null
    say "Flask arrêté (pid $(cat "$FLASK_PID_FILE"))"
  elif is_port_open "$PORT_FLASK"; then
    pkill -f "web_app" 2>/dev/null
    say "Flask arrêté (port $PORT_FLASK)"
  else
    ok "Flask déjà arrêté"
  fi
  rm -f "$FLASK_PID_FILE"
}

stop_ollama() {
  if [ -f "$OLLAMA_PID_FILE" ] && kill -0 "$(cat "$OLLAMA_PID_FILE")" 2>/dev/null; then
    kill "$(cat "$OLLAMA_PID_FILE")" 2>/dev/null
    say "Ollama arrêté (pid $(cat "$OLLAMA_PID_FILE"))"
  elif is_port_open "$PORT_OLLAMA"; then
    pkill -f "ollama serve" 2>/dev/null
    say "Ollama arrêté (port $PORT_OLLAMA)"
  else
    ok "Ollama déjà arrêté"
  fi
  rm -f "$OLLAMA_PID_FILE"
}

# --- Statut -----------------------------------------------------------------
show_status() {
  echo ""
  echo "  ┌─────────────────────────────────────────────────────────┐"
  echo "  │            Agent de jurisprudence (fiqh)                │"
  echo "  └─────────────────────────────────────────────────────────┘"
  if is_port_open "$PORT_OLLAMA"; then
    ok "Ollama      : actif sur http://127.0.0.1:$PORT_OLLAMA"
  else
    warn "Ollama      : arrêté"
  fi
  if is_port_open "$PORT_FLASK"; then
    ok "Interface   : actif sur http://127.0.0.1:$PORT_FLASK  ← ouvrir dans le navigateur"
  else
    warn "Interface   : arrêtée"
  fi
  echo ""
  if [ -f "$FLASK_LOG" ]; then
    say "Logs : $FLASK_LOG (Flask) / $OLLAMA_LOG (Ollama)"
  fi
}

# --- Mode par défaut : démarrer + afficher + suivre les logs -----------------
run_default() {
  start_ollama || true
  start_flask || true
  show_status
  echo ""
  say "Suivi des logs du serveur (Ctrl+C pour quitter)…"
  tail -f "$FLASK_LOG" 2>/dev/null
}

# --- Point d'entrée ---------------------------------------------------------
case "${1:-}" in
  --status)  show_status ;;
  --stop)    stop_flask; stop_ollama ;;
  --restart) stop_flask; stop_ollama; sleep 2; run_default ;;
  --logs)    tail -f "$FLASK_LOG" 2>/dev/null || warn "Log introuvable : $FLASK_LOG" ;;
  ""|--run)  run_default ;;
  *)
    echo "Usage : $0 [--status|--stop|--restart|--logs]" >&2
    exit 1
    ;;
esac
