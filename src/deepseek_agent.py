#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Agent de jurisprudence (fiqh) piloté par DeepSeek (API cloud, format OpenAI).

REMARQUE DE GARDE-FOU (utilisateur) : aucun contenu d'Internet ne peut être
récupéré ici (les appels web sont bloqués dans ce poste de travail) ; ce module
interroge uniquement l'API DeepSeek pour le LLM.

Rôle de ce module — remplacer la sélection FIXE (k=5 déterministe) par une
sélection AGENTIQUE :
  1. rappel hybride ~60 candidats (pipeline arabe-d'abord existant, `RagEngine.search`),
  2. DeepSeek raisonne sur les candidats (contexte + préférences par thème +
     historique récent + validations persistées) et sélectionne 3 à 5 hadiths
     avec justification, en JSON (mode non-thinking : pas de CoT exposé),
  3. DeepSeek rédige la réponse finale sur ces seuls hadiths (SYSTEM_PROMPT).

Mémoire persistée (data/agent_memory.json) :
  - `history` : historique de conversation (question/réponse, avec sid utilisés),
  - `theme_prefs` : préférences par thème (niveaux de fidélité, hadiths favoris),
  - `validations` : validations/corrections des choix faits dans l'UI.
Les tables `selected` (hadiths autorisés) restent la source de vérité ; la
mémoire d'apprentissage est un SUR-ensemble dérivé, elle ne déverrouille jamais
un hadith non autorisé.

Config : variables d'environnement (lues une fois au démarrage).
  DEEPSEEK_API_KEY  (requis pour le mode agentique DeepSeek ; aucun repli
                     automatique — l'utilisateur choisit le LLM dans l'UI)
  DEEPSEEK_BASE_URL (défaut https://api.deepseek.com)
  DEEPSEEK_MODEL    (défaut deepseek-v4-flash)
  DEEPSEEK_TIMEOUT  (défaut 120 s)
"""
import json
import os
import re
import threading
import time

try:
    import requests
    _REQUESTS_OK = True
except Exception:  # pragma: no cover
    _REQUESTS_OK = False

# --------------------------------------------------------------------------
# Chargement du fichier .env local (jamais commité) — sans dépendance externe.
# Le .env est lu UNIQUEMENT ici, au démarrage : la clé API n'est jamais stockée
# en clair dans le code, ni dans la base, ni dans l'historique.
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_env_file(path=None) -> None:
    """Mini-lecteur .env : `KEY=VALUE` (une par ligne, `#` = commentaire).

    Ne surcharge JAMAIS une variable déjà présente dans l'environnement
    (les variables d'environnement du poste priment sur le fichier .env).
    """
    try:
        with open(path or os.path.join(BASE_DIR, ".env"), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key, val = key.strip(), val.strip().strip('"').strip("'")
                if key and not os.environ.get(key):
                    os.environ[key] = val
    except OSError:
        pass  # pas de .env : seules les variables d'environnement comptent


_load_env_file()

# --------------------------------------------------------------------------
# Configuration (lue au chargement ; modifiable pour les tests)
# --------------------------------------------------------------------------
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip().rstrip("/")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash").strip() or "deepseek-v4-flash"
DEEPSEEK_TIMEOUT = float(os.environ.get("DEEPSEEK_TIMEOUT", "120"))

# Budget latence utilisateur : 5-15 s. Le mode non-thinking (CoT désactivé) est
# le défaut : il est le SEUL compatible avec ce budget sur deepseek-v4-flash.
DEEPSEEK_THINKING = os.environ.get("DEEPSEEK_THINKING", "0") == "1"
DEEPSEEK_REASONING_EFFORT = os.environ.get("DEEPSEEK_REASONING_EFFORT", "low")

# Sélection agentique : le LLM choisit entre MIN et MAX hadiths (justifiés).
SELECT_MIN_HADITHS = 3
SELECT_MAX_HADITHS = 5
# Budget de sortie de la sélection : le thinking est désactivé explicitement
# (thinking: {"type": "disabled"}), donc le modèle n'émet plus de reasoning_content
# et le budget sert entièrement au JSON de sortie. 6000 laisse une marge confortable.
SELECT_MAX_TOKENS = int(os.environ.get("FIQH_SELECT_MAX_TOKENS", "6000"))
# Taille du rappel candidat transmis au LLM (pool hybride ~60, budget tokens).
CANDIDATE_POOL = int(os.environ.get("FIQH_CANDIDATE_POOL", "60"))

# NB : plus aucun repli automatique Ollama — l'utilisateur choisit explicitement
# le LLM (DeepSeek ou Qwen) dans l'UI avant de lancer la question.

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMORY_PATH = os.path.join(BASE_DIR, "data", "agent_memory.json")

_LOCK = threading.Lock()
_MEMORY = None          # cache en mémoire du fichier mémoire (avec verrou)
_MEMORY_TS = 0.0        # horodatage du dernier rechargement disque

_DEFAULT_MEMORY = {"version": 2, "history": [], "theme_prefs": {}, "validations": []}


def _load_memory(force: bool = False) -> dict:
    """Charge (une fois par changement disque) la mémoire persistée."""
    global _MEMORY, _MEMORY_TS
    if not force and _MEMORY is not None:
        try:
            if os.path.getmtime(MEMORY_PATH) <= _MEMORY_TS:
                return _MEMORY
        except OSError:
            return _MEMORY
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            mem = json.load(f)
        mem.setdefault("version", 2)
        mem.setdefault("history", [])
        mem.setdefault("theme_prefs", {})
        mem.setdefault("validations", [])
    except Exception:
        mem = dict(_DEFAULT_MEMORY)
    _MEMORY, _MEMORY_TS = mem, time.time()
    return mem


def _save_memory(mem: dict) -> None:
    """Écrit la mémoire sur disque (atomique : fichier temporaire + rename)."""
    global _MEMORY, _MEMORY_TS
    tmp = MEMORY_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=1)
    os.replace(tmp, MEMORY_PATH)
    _MEMORY, _MEMORY_TS = mem, time.time()


def _mutate_memory(fn):
    """Accès exclusif + persistance de la mémoire (thread-safe)."""
    global _MEMORY
    with _LOCK:
        mem = _load_memory()
        fn(mem)
        _save_memory(mem)
        return mem


def append_history(q: str, response: str, used_sids: list, model: str = "") -> None:
    """Ajoute un échange question/réponse à l'historique (borné à 40 tours)."""
    def fn(mem):
        mem.setdefault("history", []).append({
            "ts": time.time(), "q": q, "a": response,
            "used_sids": [int(s) for s in used_sids], "model": model})
        mem["history"] = mem["history"][-40:]
    _mutate_memory(fn)


def record_validation(sid: int, action: str, question: str = "", note: str = "") -> None:
    """Persiste une validation/correction d'un choix de hadith fait dans l'UI.

    `action` : "approve" (l'utilisateur confirme que le hadith était pertinent)
               ou "reject" (l'utilisateur juge que le hadith était hors-sujet).
    """
    sid = int(sid)
    def fn(mem):
        mem.setdefault("validations", []).append({
            "ts": time.time(), "sid": sid, "action": action,
            "question": question or "", "note": note or ""})
        mem["validations"] = mem["validations"][-200:]
    _mutate_memory(fn)


def record_theme_pref(category_fr: str, key: str, value) -> None:
    """Enregistre une préférence par thème (ex. fidélité au texte = 0.7)."""
    def fn(mem):
        mem.setdefault("theme_prefs", {}).setdefault(category_fr, {})[key] = value
    _mutate_memory(fn)


def theme_context(category_fr: str = "") -> str:
    """Sérialise les préférences par thème (toutes, ou limitées à une catégorie)."""
    mem = _load_memory()
    prefs = mem.get("theme_prefs", {})
    if category_fr and category_fr in prefs:
        prefs = {category_fr: prefs[category_fr]}
    if not prefs:
        return ""
    return json.dumps(prefs, ensure_ascii=False)


def recent_history(limit: int = 6) -> list:
    """Derniers échanges (bornés) — sans les réponses complètes pour le budget tokens."""
    mem = _load_memory()
    out = []
    for e in mem.get("history", [])[-limit:]:
        out.append({"q": e.get("q", ""), "used_sids": e.get("used_sids", [])})
    return out


def validation_weights() -> dict:
    """Poids d'ajustement par sid dérivés des validations persistées.

    approve → +1.0, reject → −1.0 (plafonné à ±3). Sert à réordonner les
    candidats soumis au LLM (l'utilisateur corrige l'agent → il apprend).
    """
    mem = _load_memory()
    w = {}
    for v in mem.get("validations", []):
        s, a = int(v.get("sid", 0)), v.get("action")
        if a == "approve":
            w[s] = min(3.0, w.get(s, 0.0) + 1.0)
        elif a == "reject":
            w[s] = max(-3.0, w.get(s, 0.0) - 1.0)
    return w


# --------------------------------------------------------------------------
# Appels API (format OpenAI, endpoint /v1/chat/completions)
# --------------------------------------------------------------------------
def _chat(messages, model: str = DEEPSEEK_MODEL, temperature: float = 0.0,
          max_tokens: int = 2500, timeout: float = DEEPSEEK_TIMEOUT,
          thinking: bool = DEEPSEEK_THINKING, reasoning_effort: str = DEEPSEEK_REASONING_EFFORT):
    """Appel Chat Completions DeepSeek. Retourne (contenu, reasoning_content)."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    # NB : le mode thinking est ACTIVÉ PAR DÉFAUT côté DeepSeek (effort high).
    # Pour le désactiver il faut l'envoyer explicitement, sinon le modèle
    # consomme tout max_tokens en reasoning_content et n'émet jamais le JSON.
    if thinking:
        payload["reasoning_effort"] = reasoning_effort
        payload["thinking"] = {"type": "enabled"}
    else:
        payload["thinking"] = {"type": "disabled"}
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    r = requests.post(f"{DEEPSEEK_BASE_URL}/v1/chat/completions",
                      json=payload, headers=headers, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    msg = (data.get("choices") or [{}])[0].get("message", {})
    return msg.get("content", ""), msg.get("reasoning_content", "")


# --------------------------------------------------------------------------
# Prompts (sélection agentique + réponse)
# --------------------------------------------------------------------------
SELECT_SYSTEM = """\
Tu es un assistant spécialisé en jurisprudence islamique (fiqh) et en sciences du hadith.
Tu reçois un POOL de hadiths candidats (déjà filtrés : tous proviennent des hadiths que
l'utilisateur a autorisés, ce sont les seuls utilisables). Ta mission : sélectionner
uniquement les hadiths réellement pertinents pour la question posée.

RÈGLES DE SÉLECTION :
1. Ne sélectionne QUE les hadiths qui apportent une preuve directe ou un éclairage
   utile à la question. Ignore les hors-sujet, les doublons et les redondances.
2. Sélectionne entre 3 et 5 hadiths. Si la question est très spécifique, 3 suffisent ;
   si elle est large (ex. « les conditions de la prière »), monte jusqu'à 5.
3. Les indications de pertinence (scores) sont des REPÈRES : le meilleur hadith n'est
   pas nécessairement le plus pertinent pour CETTE question. Fie-toi au contenu.
4. Les notes « validation utilisateur » et « préférence de thème » peuvent ajuster le
   choix : un hadith que l'utilisateur a déjà validé pour un thème similaire est
   prioritaire ; un hadith rejeté doit être évité sauf preuve contraire.
5. L'historique récent de la conversation peut aider à comprendre la question (ex.
   « et pour les femmes ? »), mais ne sélectionne pas un hadith absent du pool.

RÉPONSE — STRICTEMENT CE JSON (aucun autre texte, pas de balises de code) :
{"selected": [{"sid": <int>, "justification": "<1 phrase max>", "reason": "<brève>"}], "reasoning": "<2-3 phrases max>"}
"""


def _build_select_prompt(question: str, candidates: list, category_fr: str = "",
                         history: list = None, theme_ctx: str = "",
                         valid_w: dict = None) -> str:
    """Construit le message de sélection (candidats formatés, compacts)."""
    lines = [f"Question : {question}", ""]
    if history:
        lines.append("Historique récent de la conversation (pour le contexte) :")
        for h in history:
            lines.append(f"  - Q : {h.get('q', '')}")
            if h.get("used_sids"):
                lines.append(f"    Hadiths utilisés : {h.get('used_sids')}")
        lines.append("")
    if category_fr:
        lines.append(f"Thème détecté : {category_fr}")
    if theme_ctx:
        lines.append(f"Préférences persistées de l'utilisateur par thème :\n{theme_ctx}")
    lines.append(f"Pool de hadiths candidats ({len(candidates)}) :\n")
    for i, c in enumerate(candidates):
        h = c["h"]
        note = ""
        w = (valid_w or {}).get(h.get("sid"))
        if w is not None and w > 0:
            note = "  [validé par l'utilisateur]"
        elif w is not None and w < 0:
            note = "  [rejeté par l'utilisateur]"
        lines.append(
            f"[{i}] --- Hadith {h.get('sid')} (pertinence {c['score']:.2f}){note} ---\n"
            f"Catégorie : {h.get('category_fr', '')}\n"
            f"Authenticité : {h.get('grading_fr', '')}\n"
            f"Texte AR : {(h.get('text_ar', '') or '')[:500]}\n"
            f"Traduction FR : {(h.get('text_fr', '') or '')[:300]}"
        )
    lines.append("")
    lines.append(
        "Sélectionne maintenant les hadiths pertinents. Réponds STRICTEMENT avec le JSON "
        "demandé, sans autre texte."
    )
    return "\n".join(lines)


def _parse_selection(raw: str, pool: list) -> list:
    """Extrait la liste [{sid, justification}] du JSON renvoyé par le LLM.

    Robuste : accepte ```json```, texte parasite, JSON tronqué ; ne retourne que
    des sid présents dans le pool (jamais un hadith non autorisé).

    NB : les sid réels sont des chaînes (ex. "1234"), mais le LLM peut les
    renvoyer comme entiers dans le JSON → on normalise tout en str().
    """
    allowed = {str(c["h"].get("sid")) for c in pool}
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except Exception:
        # JSON tronqué : on tente de réparer en capturant les sid cités.
        sids = [str(x) for x in re.findall(r'"sid"\s*:\s*(\d+)', raw)]
        return [s for s in dict.fromkeys(sids) if s in allowed]
    out = []
    for item in data.get("selected", []):
        sid = str(item.get("sid"))
        if sid in allowed and sid not in {x["sid"] for x in out}:
            out.append({"sid": sid,
                        "justification": str(item.get("justification", ""))[:160],
                        "reason": str(item.get("reason", ""))[:160]})
    return out


def _final_response(question: str, selected: list, category_fr: str = "",
                    theme_ctx: str = "", model: str = DEEPSEEK_MODEL) -> str:
    """Appelle DeepSeek pour la réponse finale sur les seuls hadiths sélectionnés.

    Réutilise le SYSTEM_PROMPT du moteur RAG (synthèse multi-hadiths, format
    bilingue, interdiction de recopier, puce = un sid).
    `model` : modèle utilisé (permet la commutation par requête).
    """
    from rag_engine import SYSTEM_PROMPT, format_hadith_for_prompt

    if not selected:
        return ("Aucun des hadiths autorisés fournis ne traite directement de cette "
                "question. Proposez les catégories de fiqh à activer.")

    sys_prompt = SYSTEM_PROMPT
    if theme_ctx:
        sys_prompt += (
            "\n\nPRÉFÉRENCES DE L'UTILISATEUR PAR THÈME (à respecter si le thème "
            "correspond) :\n" + theme_ctx)

    context = "\n\n".join(format_hadith_for_prompt(c["h"], c["score"]) for c in selected)
    user_prompt = (
        f"Question : {question}\n\n"
        f"Hadiths autorisés sélectionnés par l'agent (pertinents pour cette question) :\n\n"
        f"{context}\n\n"
        "MAINTENANT, applique la méthode de synthèse multi-hadiths puis rédige ta réponse. "
        "Structure OBLIGATOIRE, à respecter exactement, dans cet ordre :\n"
        "## الإجابة بالعربية\n"
        "## Réponse en français\n"
        "## الأدلة — Preuves utilisées\n"
        "Commence directement par la section « ## الإجابة بالعربية », sans préambule."
    )
    try:
        content, _ = _chat(
            [{"role": "system", "content": sys_prompt},
             {"role": "user", "content": user_prompt}],
            model=model, max_tokens=3000)
        if content.strip():
            return content
        # API OK mais contenu vide (ex. modèle de raisonnement qui a consommé
        # tout le budget en reasoning_content) → erreur explicite, jamais de
        # repli silencieux ni de réponse « vide ».
        raise RuntimeError("l'API a renvoyé un contenu vide (budget de "
                           "raisonnement épuisé avant l'émission de la réponse)")
    except Exception as e:
        # PLUS AUCUN REPLI OLLAMA AUTOMATIQUE : l'utilisateur a choisi
        # explicitement DeepSeek ; un échec doit remonter à l'UI.
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code in (401, 403):
            cause = ("la clé API DeepSeek est manquante ou invalide "
                     "(erreur 401/403)")
        elif code == 429:
            cause = "le quota de l'API DeepSeek est dépassé (erreur 429)"
        elif isinstance(e, requests.exceptions.Timeout):
            cause = "l'API DeepSeek ne répond pas dans le délai imparti"
        else:
            cause = f"erreur LLM : {e}"
        raise RuntimeError(f"LLM choisi (DeepSeek) en échec lors de la réponse : {cause}") from e


# --------------------------------------------------------------------------
# Pipeline principal
# --------------------------------------------------------------------------
def select_hadiths(question: str, candidates: list, category_fr: str = "") -> list:
    """Sélection agentique : DeepSeek choisit les hadiths parmi le pool candidat.

    Retourne une liste d'objets {'h': dict, 'score': float, 'justification': str}
    (0 à 5 éléments). En cas d'échec API → lève RuntimeError (aucun repli
    automatique : l'utilisateur choisit explicitement le LLM).
    """
    valid_w = validation_weights()
    history = recent_history()
    theme_ctx = theme_context(category_fr)
    prompt = _build_select_prompt(question, candidates, category_fr,
                                  history, theme_ctx, valid_w)
    try:
        # NB : le thinking est désactivé explicitement (thinking: {"type":
        # "disabled"}) → le modèle n'émet plus de reasoning_content et le budget
        # max_tokens sert entièrement au JSON de sortie (finish_reason: stop).
        raw, _ = _chat([{"role": "system", "content": SELECT_SYSTEM},
                        {"role": "user", "content": prompt}],
                       max_tokens=SELECT_MAX_TOKENS)
        chosen = _parse_selection(raw, candidates)
        if not chosen:
            # PLUS AUCUN REPLI AUTOMATIQUE : l'utilisateur choisit explicitement
            # le LLM ; un échec doit remonter à l'UI, jamais être masqué.
            raise RuntimeError(
                "DeepSeek n'a renvoyé aucun JSON de sélection exploitable "
                "(contenu vide ou illisible).")
    except Exception as e:
        # PLUS AUCUN REPLI DÉTERMINISTE : l'erreur remonte au wrapper → UI.
        raise RuntimeError(f"LLM choisi (DeepSeek) en échec lors de la sélection : {e}") from e

    # Bornage strict [MIN, MAX] ; si trop peu de pertinents → tout ce qui reste.
    idx = {c["h"]["sid"]: c for c in candidates}
    out = []
    for item in chosen:
        c = idx.get(item["sid"])
        if c is not None:
            out.append({"h": c["h"], "score": c["score"],
                        "justification": item.get("justification", "")})
    if len(out) < SELECT_MIN_HADITHS:
        # Complète avec les meilleurs candidats restants (jamais au-delà de MAX).
        have = {x["h"]["sid"] for x in out}
        for c in candidates:
            if len(out) >= SELECT_MAX_HADITHS:
                break
            if c["h"]["sid"] not in have:
                out.append({"h": c["h"], "score": c["score"], "justification": ""})
                have.add(c["h"]["sid"])
    return out[:SELECT_MAX_HADITHS]


def agent_answer(question: str, pool_size: int = CANDIDATE_POOL,
                 k_retrieval: int = None,
                 engine=None, model: str = None) -> dict:
    """Pipeline complet agentique.

    1. Rappel hybride (arabe-d'abord) → pool candidat (~60).
    2. DeepSeek sélectionne 3-5 hadiths (JSON justifié).
    3. DeepSeek rédige la réponse finale sur ces seuls hadiths.
    4. Persistance : historique + compteurs d'apprentissage.

    `engine` : RagEngine DÉJÀ chargé (réutilisé par le serveur Flask pour éviter
    de re-construire l'index à chaque requête) ; si None, il est créé/chargé ici.
    `model` : surcharge du modèle DeepSeek (commutation par requête, cf.
    web_app.py). La mémoire et l'historique enregistrent ce modèle.

    Retour : dict JSON avec question, pool, selected, response, métadonnées.
    """
    from rag_engine import RagEngine

    # Défauts résolus au moment de l'appel (commutation par requête via
    # web_app.py ; `model=None` → DEEPSEEK_MODEL courant).
    if k_retrieval is None:
        k_retrieval = pool_size
    if model is None:
        model = DEEPSEEK_MODEL

    t0 = time.time()
    if engine is None:
        engine = RagEngine()
    n = engine.load()
    if n == 0:
        return {"error": "Aucun hadith sélectionné. Cochez des hadiths dans l'UI.",
                "question": question}

    results = engine.search(question, k=k_retrieval)
    if not results:
        return {"error": "Aucun hadith candidat trouvé pour cette question.",
                "question": question}

    # Détection du thème (pour la mémoire par thème) — réutilise la logique du moteur.
    cdef = engine._detect_topic(question)
    category_fr = ""
    if cdef is not None:
        for cn, cd in engine.topics.get("categories", {}).items():
            if cd is cdef:
                category_fr = cn
                break

    candidates = [{"h": h, "score": s} for h, s in results]
    t_pool = time.time()

    try:
        selected = select_hadiths(question, candidates, category_fr)
    except Exception as e:
        return {"error": f"Erreur de sélection : {e}", "question": question}
    t_select = time.time()

    try:
        response = _final_response(question, selected, category_fr,
                                   theme_context(category_fr))
    except Exception as e:
        return {"error": f"Erreur de réponse : {e}", "question": question}
    t_end = time.time()

    used_sids = [x["h"]["sid"] for x in selected]
    try:
        append_history(question, response, used_sids, model=model)
    except Exception:
        pass

    return {
        "question": question,
        "hadiths_indexed": n,
        "category": category_fr,
        "pool": [{"sid": c["h"]["sid"], "score": c["score"],
                  "category": c["h"].get("category_fr", ""),
                  "title": c["h"].get("title_fr", ""),
                  "references": c["h"].get("references_ar", "")}
                 for c in candidates],
        "selected": [{"sid": x["h"]["sid"], "score": x["score"],
                      "justification": x.get("justification", ""),
                      "category": x["h"].get("category_fr", ""),
                      "title": x["h"].get("title_fr", ""),
                      "text_ar": x["h"].get("text_ar", ""),
                      "text_fr": x["h"].get("text_fr", ""),
                      "references": x["h"].get("references_ar", ""),
                      "grading_fr": x["h"].get("grading_fr", "")}
                     for x in selected],
        "response": response,
        "timings": {"pool_s": round(t_pool - t0, 2),
                    "select_s": round(t_select - t_pool, 2),
                    "final_s": round(t_end - t_select, 2),
                    "total_s": round(t_end - t0, 2)},
        "model": model,
    }



def api_available() -> bool:
    """True si une clé API DeepSeek est configurée (aucun repli automatique :
    l'utilisateur choisit explicitement le LLM dans l'UI)."""
    return bool(DEEPSEEK_API_KEY) and _REQUESTS_OK


def agent_status() -> dict:
    """État de santé du pipeline agentique (exposé à l'UI, sans appel API).

    Retourne les paramètres effectifs du moteur : modèle DeepSeek configuré,
    mode thinking, taille du pool candidat et disponibilité. Aucun repli
    automatique : l'utilisateur choisit explicitement le LLM dans l'UI.
    """
    return {
        "api_key": bool(DEEPSEEK_API_KEY),
        "requests_ok": _REQUESTS_OK,
        "available": api_available(),
        "model": DEEPSEEK_MODEL,
        "thinking": DEEPSEEK_THINKING,
        "reasoning_effort": DEEPSEEK_REASONING_EFFORT,
        "candidate_pool": CANDIDATE_POOL,
        "select_min": SELECT_MIN_HADITHS,
        "select_max": SELECT_MAX_HADITHS,
    }
