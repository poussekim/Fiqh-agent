# ============================================================================
#  Makefile — Agent de jurisprudence (fiqh) arabe/français
#
#  Raccourcis de commandes pour installer, lancer et gérer l'agent.
#  Usage :  make <cible>
# ============================================================================

SHELL := /bin/bash

# --- Cibles principales -----------------------------------------------------

.PHONY: help install run status stop restart logs check clean test

help: ## Affiche cette aide
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Installe les dépendances (venv + pip install)
	./install.sh

run: ## Démarre Ollama + Flask et suit les logs
	./run.sh

status: ## Affiche l'état des services
	./run.sh --status

stop: ## Arrête Flask puis Ollama
	./run.sh --stop

restart: ## Redémarre les deux services
	./run.sh --restart

logs: ## Suit les logs Flask
	./run.sh --logs

check: ## Vérifie que l'installation est valide
	./install.sh --check

clean: ## Supprime le venv et les artefacts temporaires
	./install.sh --clean
	rm -f *.log *.pid
	rm -rf __pycache__ src/__pycache__ scripts/__pycache__
	@echo "Nettoyage terminé."

test: ## Lance les tests de diagnostic
	@if [ -x .venv/bin/python ]; then \
		.venv/bin/python -c "import sys; sys.path.insert(0,'src'); import rag_engine, web_app, collector, translator, deepseek_agent; print('Modules OK')"; \
	else \
		echo "venv introuvable — lancez 'make install' d'abord"; \
	fi
