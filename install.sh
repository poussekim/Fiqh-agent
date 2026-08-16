#!/usr/bin/env bash
# ============================================================================
#  install.sh — Installation automatique de l'agent de jurisprudence (fiqh)
#
#  Crée un environnement virtuel Python, installe toutes les dépendances et
#  vérifie que le projet s'importe correctement. Conçu pour fonctionner sur
#  un serveur distant (Linux, Python 3.12).
#
#  Usage :
#      ./install.sh            installe tout (venv + dépendances + vérif)
#      ./install.sh --check    vérifie seulement que l'installation est bonne
#      ./install.sh --clean    supprime le venv puis réinstalle de zéro
#
#  Après installation, lancez le serveur avec :  ./run.sh
# ============================================================================
set -euo pipefail

# --- Chemins ----------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$WORKSPACE_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"
REQ_FILE="$SCRIPT_DIR/requirements.txt"

# --- Utilitaires ------------------------------------------------------------
say()  { printf '\033[1;34m[install]\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m[OK]\033[0m   %s\n' "$*"; }
warn() { printf '\033[1;33m[!!]\033[0m  %s\n' "$*"; }
die()  { printf '\033[1;31m[ERREUR]\033[0m %s\n' "$*"; exit 1; }

# --- Trouver un Python 3.12 -------------------------------------------------
find_python() {
  for py in python3.12 python3.11 python3.10 python3; do
    if command -v "$py" >/dev/null 2>&1; then
      local ver
      ver="$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "0.0")"
      if [ "$ver" = "3.12" ] || [ "$ver" = "3.11" ] || [ "$ver" = "3.10" ]; then
        echo "$py"
        return 0
      fi
    fi
  done
  return 1
}

# --- Vérification de l'installation -----------------------------------------
check_install() {
  say "Vérification de l'installation…"
  [ -x "$VENV_PY" ] || die "venv introuvable : $VENV_DIR (lancez ./install.sh)"
  "$VENV_PY" --version
  "$VENV_PY" -m pip --version
  "$VENV_PY" -c "import flask, rank_bm25, sentence_transformers, faiss, numpy, requests, bs4, matplotlib; print('Toutes les dépendances sont importables.')" \
    || die "Certaines dépendances manquent — relancez ./install.sh"
  # Import des modules du projet
  ( cd "$SCRIPT_DIR" && "$VENV_PY" -c "import sys; sys.path.insert(0,'src'); import rag_engine, web_app, collector, translator, deepseek_agent; print('Modules du projet importables.')" ) \
    || die "Les modules du projet ne s'importent pas."
  ok "Installation valide."
}

# --- Installation -----------------------------------------------------------
do_install() {
  local PY
  PY="$(find_python)" || die "Aucun Python 3.10+ trouvé. Installez Python 3.12 (ex: apt install python3.12 python3.12-venv)."
  say "Python détecté : $PY ($("$PY" --version))"

  # Créer le venv s'il n'existe pas
  if [ ! -x "$VENV_PY" ]; then
    say "Création du venv : $VENV_DIR"
    "$PY" -m venv "$VENV_DIR"
  else
    ok "venv déjà présent : $VENV_DIR"
  fi

  # Mettre à jour pip
  say "Mise à jour de pip…"
  "$VENV_PY" -m pip install --upgrade pip

  # Installer les dépendances
  say "Installation des dépendances depuis $REQ_FILE…"
  "$VENV_PY" -m pip install -r "$REQ_FILE"

  ok "Installation terminée."
  check_install
}

# --- Nettoyage --------------------------------------------------------------
do_clean() {
  if [ -d "$VENV_DIR" ]; then
    say "Suppression du venv : $VENV_DIR"
    rm -rf "$VENV_DIR"
  else
    ok "Aucun venv à supprimer."
  fi
  do_install
}

# --- Point d'entrée ---------------------------------------------------------
case "${1:-}" in
  --check) check_install ;;
  --clean) do_clean ;;
  ""|--install) do_install ;;
  *)
    echo "Usage : $0 [--check|--clean]" >&2
    exit 1
    ;;
esac
