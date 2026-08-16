# ☪ Agent Fiqh — Jurisprudence islamique par les hadiths

Agent de jurisprudence islamique (fiqh) basé sur les hadiths du Prophète Muhammad (SAW). Il utilise la **RAG** (Retrieval-Augmented Generation) avec un **LLM local sur CPU** pour répondre aux questions de jurisprudence, **uniquement à partir des hadiths que vous avez sélectionnés**.

**Bilingue arabe + français** — posez vos questions dans l'une ou l'autre langue.

---

## ✨ Fonctionnalités

- 📚 **7 collections de hadiths** : Sahih al-Bukhari, Sahih Muslim, Sunan Abi Dawud, Jami' at-Tirmidhi, Sunan an-Nasa'i, Sunan Ibn Majah, Muwatta' Malik
- ☑️ **Sélection libre des hadiths** : vous choisissez exactement quels hadiths l'agent peut utiliser pour l'interprétation (interface web à cases à cocher)
- 🔍 **RAG hybride** : recherche par embeddings multilingues (FAISS) + BM25 pour trouver les hadiths les plus pertinents
- 🤖 **Deux moteurs de réponse** :
  - **DeepSeek (API)** — sélection agentique : le LLM choisit lui-même 3-5 hadiths justifiés parmi ~60 candidats, puis rédige la réponse
  - **Qwen (Ollama local)** — RAG classique : les 5 hadiths les plus pertinents sont injectés dans le prompt, réponse générée localement sur CPU
- 🌐 **Interface web** : sélection des hadiths + pose de questions, en arabe et en français
- 🧠 **Comportement déclaratif** : les thèmes (wudu, ghusl, prière, jeûne…) sont définis dans `data/fiqh_topics.json` — modifiez ce fichier pour étendre l'agent sans toucher au code

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Interface Web (Flask)                    │
│  /api/ask    → RAG classique (Qwen local, Ollama)           │
│  /api/agent  → Pipeline agentique (DeepSeek API)            │
│  /api/select → Sélection des hadiths autorisés              │
└──────────────┬──────────────────────────────┬───────────────┘
               │                              │
               ▼                              ▼
┌──────────────────────────┐   ┌──────────────────────────────┐
│      RagEngine           │   │      DeepSeekAgent           │
│  • Embeddings FAISS      │   │  • Rappel hybride (~60)      │
│  • BM25                  │   │  • Sélection justifiée 3-5   │
│  • Index disque (cache)  │   │  • Réponse finale            │
└──────────────┬───────────┘   └──────────────┬───────────────┘
               │                              │
               ▼                              ▼
┌─────────────────────────────────────────────────────────────┐
│              data/fiqh.db (SQLite)                          │
│  • hadiths : texte arabe + traduction française             │
│  • selected : hadiths autorisés par l'utilisateur           │
└─────────────────────────────────────────────────────────────┘
```

### Flux de la sélection agentique (mode DeepSeek)

1. **Rappel hybride** : la question est comparée à tous les hadiths autorisés (embeddings + BM25) → ~60 candidats
2. **Sélection** : le LLM choisit 3-5 hadiths pertinents, avec justification pour chacun
3. **Réponse** : le LLM rédige la réponse finale **uniquement** à partir des hadiths sélectionnés

---

## 📦 Prérequis

- **Python 3.10+** (recommandé : 3.12)
- **Ollama** avec le modèle `qwen3:1.7b` (pour le mode local)
- **Clé API DeepSeek** (pour le mode agentique) — optionnel mais recommandé

---

## 🚀 Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/poussekim/Fiqh-agent.git
cd Fiqh-agent

# 2. Installer les dépendances (crée un venv)
./install.sh

# 3. Configurer la clé API DeepSeek (optionnel pour le mode agentique)
cp .env.example .env   # puis éditez .env avec votre clé
```

### Alternative avec Make

```bash
make install    # équivalent à ./install.sh
```

---

## ▶️ Lancement

```bash
./run.sh
```

Puis ouvrez **http://127.0.0.1:5055** dans votre navigateur.

### Commandes utiles

| Commande | Description |
|---|---|
| `./run.sh` | Démarre Ollama + Flask et suit les logs |
| `./run.sh --status` | Affiche l'état des services |
| `./run.sh --stop` | Arrête Flask puis Ollama |
| `./run.sh --restart` | Redémarre les deux services |
| `./run.sh --logs` | Suit les logs Flask |

### Alternative avec Make

```bash
make run        # démarre les services
make status     # état des services
make stop       # arrête les services
make restart    # redémarre les services
make logs       # suit les logs
```

---

## 🖥️ Utilisation

### 1. Sélection des hadiths

Dans l'onglet **« 📚 Sélection des hadiths »** :
- Parcourez les hadiths par catégorie ou recherchez par mot-clé (arabe ou français)
- Cochez les hadiths que vous autorisez pour l'interprétation
- Utilisez « Tout cocher » / « Décocher tout » par catégorie

> ⚠️ **L'agent ne répondra qu'à partir des hadiths que vous avez cochés.** C'est votre contrôle total sur les sources autorisées.

### 2. Poser une question

Dans l'onglet **« ❓ Poser une question »** :
- Écrivez votre question en arabe ou en français
- Choisissez le moteur :
  - **DeepSeek (API)** — sélection agentique, meilleure qualité de réponse
  - **Qwen (Ollama local)** — RAG classique, 100% local, sans API

---

## 📁 Structure du projet

```
Fiqh-agent/
├── src/
│   ├── web_app.py          # Interface web Flask (routes /api/*)
│   ├── rag_engine.py       # Moteur RAG (FAISS + BM25, index, prompt)
│   ├── deepseek_agent.py   # Pipeline agentique (sélection + réponse)
│   ├── collector.py        # Collecte des hadiths (scraping)
│   └── translator.py       # Traduction arabe ↔ français
├── data/
│   ├── fiqh.db             # Base SQLite (hadiths + sélection) — non commité
│   ├── fiqh_topics.json    # Config déclarative des thèmes
│   ├── fiqh_lexicon.json   # Lexique arabe-français
│   ├── agent_memory.json   # Mémoire de l'agent
│   ├── index.npy           # Index FAISS (cache)
│   └── meta.json           # Métadonnées de l'index
├── install.sh              # Installation automatique
├── run.sh                  # Démarrage / arrêt des services
├── requirements.txt        # Dépendances Python
└── Makefile                # Raccourcis de commandes
```

---

## 🧩 Personnalisation

### Ajouter un thème

Modifiez `data/fiqh_topics.json` :

```json
{
  "nom_du_theme": {
    "mots_cles": ["mot1", "mot2", "mot1_ar"],
    "sous_themes": {
      "sous_theme": ["mot_cle_1", "mot_cle_2"]
    }
  }
}
```

### Ajouter des hadiths

Utilisez `src/collector.py` pour collecter de nouvelles sources, ou insérez-les directement dans la table `hadiths` de `data/fiqh.db`.

---

## 🔒 Sécurité

- **Aucun secret dans le code** : la clé API DeepSeek est lue depuis l'environnement (`DEEPSEEK_API_KEY`), jamais codée en dur
- **`.env` exclu** du dépôt (protégé par `.gitignore`)
- **Modèles LLM locaux** (`models/`) exclus du dépôt
- **Base de données** (`data/fiqh.db`) exclue du dépôt

---

## 📜 Licence

Ce projet est publié à des fins éducatives et de recherche. Les textes des hadiths appartiennent à leurs auteurs originaux et sont utilisés à des fins de référence.

---

## 🙏 Remerciements

- **Ollama** pour l'exécution locale des LLM sur CPU
- **sentence-transformers** pour les embeddings multilingues
- **FAISS** pour la recherche vectorielle
- **DeepSeek** pour l'API de sélection agentique
