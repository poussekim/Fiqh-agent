#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Traducteur FR → AR pour la recherche dans le corpus de hadiths.

DIRECTIVE FONDAMENTALE (validée avec l'utilisateur) :
  La sélection / le classement / l'application du modèle se font TOUJOURS sur les
  hadiths ARABES. Les mots-clés français de la question sont d'abord traduits en
  arabe ; la recherche hybride (FAISS + BM25) s'exécute ensuite sur le texte arabe
  uniquement. Le français n'intervient qu'à la restitution (affichage bilingue).

PIPELINE DE TRADUCTION — 4 couches cumulatives :
  L1. Détection de script : si la question est déjà (quasi) entièrement en arabe,
      elle est utilisée telle quelle — on évite toute traduction inutile.
  L2. Lexique de configuration : data/fiqh_topics.json (détection FR/AR par thème,
      mots-clés de sous-thèmes, query_expand).
  L3. Lexique semi-manuel : data/fiqh_lexicon.json (le grand lexique éditable,
      c'est L'UTILISATEUR qui contrôle les traductions utilisées pour la sélection).
  L4. Repli LLM local (Ollama) : traduction des termes de jurisprudence restants,
      mise en cache par question normalisée. Uniquement si la couverture des
      couches L2+L3 est insuffisante sur les tokens significatifs.

Sortie : union de tokens arabes normalisés et racinisés (cf. _normalize_ar/_stem_ar
de rag_engine) — c'est cette liste qui alimente FAISS + BM25 sur l'arabe.
"""
import json
import os
import re
from functools import lru_cache

# ---------------------------------------------------------------------- Constantes
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEXICON_PATH = os.path.join(BASE_DIR, "data", "fiqh_lexicon.json")
TOPICS_PATH = os.path.join(BASE_DIR, "data", "fiqh_topics.json")
CACHE_PATH = os.path.join(BASE_DIR, "data", "translation_cache.json")

# Modèle local par défaut (Ollama) pour le repli L4.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
LLM_MODEL = os.environ.get("FIQH_TRANSLATOR_MODEL", "qwen3:1.7b")

# Couverture minimale de tokens significatifs (L2+L3) en dessous de laquelle on
# déclenche le repli LLM. 0.55 = 55 % des tokens significatifs couverts.
MIN_COVERAGE = float(os.environ.get("FIQH_TRANSLATOR_MIN_COVERAGE", "0.55"))
# Nombre maximal de tokens significatifs à considérer pour le calcul de couverture.
MAX_TOKENS = 12

# Tokens non-lexicaux : mots interrogatifs, auxiliaires et verbes génériques.
# Ce ne sont PAS des termes de jurisprudence : ils n'entrent pas dans le calcul
# de couverture L2+L3 (sinon ils déclencheraient inutilement le repli LLM L4).
_NON_LEXICAL_TOKENS = {
    "comment", "pourquoi", "quand", "combien", "quel", "quelle", "quels", "quelles",
    "qui", "que", "quoi", "ou", "est", "sont", "ai", "as", "a", "avons", "avez", "ont",
    "etre", "avoir", "faire", "peut", "peuvent", "pourrait", "peux", "vouloir", "veux",
    "doit", "doivent", "estce", "y", "il", "elle", "on", "ce", "cest",
}

# Prompt du repli LLM (L4) : réponse STRICTEMENT limitée à une liste de mots arabes.
_TRANSLATE_PROMPT = (
    "Tu es un traducteur spécialisé en jurisprudence islamique (fiqh). "
    "Traduis en arabe les termes de jurisprudence de cette question française :\n"
    "« {question} »\n"
    "Réponds UNIQUEMENT par une liste de mots arabes séparés par des virgules, "
    "sans ponctuation ajoutée, sans phrase, sans explication, sans numérotation, "
    "sans le mot « Traduction »."
)

# ---------------------------------------------------------------------- Normalisation
_AR_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u06E0-\u06E4]")
_FR_STOP = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "a", "au", "aux", "et", "ou",
    "en", "dans", "pour", "par", "sur", "avec", "sans", "vers", "chez", "que", "qui", "quoi",
    "dont", "est", "sont", "etait", "ont", "avoir", "etre", "faire", "fait", "pas", "ne",
    "plus", "moins", "aussi", "tres", "tout", "tous", "toute", "toutes", "cela", "cette",
    "ce", "ces", "cet", "je", "tu", "il", "elle", "nous", "vous", "ils", "elles", "mon",
    "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses", "notre", "votre", "leur", "leurs",
    "moi", "toi", "lui", "se", "si", "comme", "quand", "alors", "mais", "donc", "car", "ni",
    "or", "y", "l", "qu", "on", "j", "s", "n", "t",
}
_ACCENTS = str.maketrans({
    "é": "e", "è": "e", "ê": "e", "ë": "e", "à": "a", "â": "a", "ä": "a",
    "ô": "o", "ö": "o", "î": "i", "ï": "i", "û": "u", "ü": "u", "ç": "c", "œ": "oe",
})


def _normalize_ar(text: str) -> str:
    """Normalise l'arabe : supprime les diacritiques (harakat), normalise alif/ya/ta marbuta."""
    if not text:
        return ""
    t = re.sub(_AR_DIACRITICS, "", text)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ى", "ي").replace("ة", "ه")
    return t


def _stem_ar(w: str) -> str:
    """Stemming arabe léger et idempotent (identique à rag_engine) : préfixes puis suffixe."""
    w = w.strip()
    prefixes = [("وال", 3), ("بال", 3), ("كال", 3), ("لل", 2), ("ال", 2), ("وب", 2),
                ("و", 1), ("ب", 1), ("ل", 1), ("ك", 1), ("ف", 1)]
    changed, passes = True, 0
    while changed and passes < 5:
        changed = False
        passes += 1
        for p, ln in prefixes:
            if w.startswith(p) and len(w) > ln + 1:
                w = w[ln:]
                changed = True
                break
    for suf in ["ها", "هم", "هن", "كم", "نا", "ه", "ك", "ن"]:
        if w.endswith(suf) and len(w) > len(suf) + 2:
            w = w[:-len(suf)]
            break
    return w


def _stem_fr(w: str) -> str:
    """Stemming français léger et conservateur (identique à rag_engine)."""
    w = w.strip()
    if len(w) <= 4:
        return w
    if w.endswith("ent") and len(w) > 6:
        w = w[:-3]
    elif w.endswith("es") and not w.endswith(("ses", "ces", "des", "les", "mes", "tes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os", "x")):
        w = w[:-1]
    return w


_AR_RE = re.compile(r"[\u0600-\u06FF]")
_WORD_RE = re.compile(r"[\w'\-]+", flags=re.UNICODE)


def tokenize_fr(text: str) -> list:
    """Tokens français normalisés (minuscule, accents, stemming, stopwords retirés).

    Retourne une liste de lemmes français — utilisée pour consulter le lexique L3
    et pour le calcul de couverture de la traduction.
    """
    t = (text or "").lower().translate(_ACCENTS)
    out = []
    for w in _WORD_RE.findall(t):
        for part in w.split("'"):
            part = part.strip("-")
            if not part or _AR_RE.search(part):
                continue
            part = _stem_fr(part)
            if part and part not in _FR_STOP:
                out.append(part)
    return out


def tokenize_ar(text: str) -> list:
    """Tokens arabes normalisés et racinisés — sortie du traducteur pour la recherche."""
    t = _normalize_ar(text or "")
    out = []
    for w in _WORD_RE.findall(t):
        w = w.strip("-'")
        if not w:
            continue
        if _AR_RE.search(w):
            out.append(_stem_ar(w))
    return out


# ---------------------------------------------------------------------- Détection de script (L1)
def _arabic_ratio(text: str) -> float:
    """Proportion de caractères arabes parmi les caractères alphabétiques."""
    alpha = [c for c in (text or "") if c.isalpha()]
    if not alpha:
        return 0.0
    return sum(1 for c in alpha if _AR_RE.match(c)) / len(alpha)


def is_arabic(text: str, threshold: float = 0.75) -> bool:
    """True si la question est essentiellement en arabe (≥ 75 % des lettres)."""
    return _arabic_ratio(text) >= threshold


# ---------------------------------------------------------------------- Lexiques L2/L3
def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Translator:
    """Traducteur FR→AR en 4 couches pour la sélection sur l'arabe."""

    @lru_cache(maxsize=1)
    def __init__(self, lexicon_path: str = LEXICON_PATH, topics_path: str = TOPICS_PATH,
                 cache_path: str = CACHE_PATH):
        self.lexicon = _load_json(lexicon_path)
        self.cache_path = cache_path
        self.cache = _load_json(cache_path)
        self.llm_client = None  # import paresseux de requests (évite la dépendance au démarrage)
        topics = _load_json(topics_path)
        self.topics = topics.get("categories", {})
        # Index de recherche inversée FR → AR sur le lexique L3 (lemmes racinisés).
        self._fr_index = {}
        for fr_key, ar_values in self.lexicon.items():
            if fr_key.startswith("_"):
                continue  # clés de métadonnées (_comment, _meta)
            for fr_lemma in tokenize_fr(fr_key):
                if isinstance(ar_values, list):
                    self._fr_index.setdefault(fr_lemma, []).extend(a for a in ar_values if a)
        # Dédoublonnage de l'index.
        self._fr_index = {k: list(dict.fromkeys(v)) for k, v in self._fr_index.items()}

    # ------------------------------------------------------------------ Couche L2 (config)
    def _layer2(self, question: str) -> list:
        """Mots-clés arabes issus de data/fiqh_topics.json (détection AR + query_expand).

        Retourne les tokens arabes de la catégorie détectée ET du sous-thème détecté.
        """
        q_fr = (question or "").lower().translate(_ACCENTS)
        q_ar = _normalize_ar(question or "")
        out = []
        for cname, cdef in self.topics.items():
            if cname.startswith("_"):
                continue  # catégories d'exemple/documentation : jamais actives
            # Détection de pertinence de la catégorie pour cette question.
            # La catégorie est pertinente si un mot-clé FR (detect_fr) ou AR
            # (detect_ar) apparaît dans la question. C'est CE test qui décide
            # si on active la catégorie (et donc son query_expand).
            detect_fr = cdef.get("detect_fr", []) or []
            detect_ar = cdef.get("detect_ar", []) or []
            fr_hit = any(kw and kw in q_fr for kw in detect_fr)
            ar_hit = any(kw and _normalize_ar(kw) in q_ar for kw in detect_ar)
            if not (fr_hit or ar_hit):
                continue  # catégorie non pertinente : on n'ajoute RIEN (ni detect_ar ni query_expand)
            # Mots-clés arabes de détection du thème présents dans la question.
            for kw in detect_ar:
                if kw and _normalize_ar(kw) in q_ar:
                    out.append(kw)
            # query_expand de la catégorie : ne garde QUE les tokens arabes dont
            # le mot-clé FR correspondant est présent dans la question, OU les
            # tokens arabes eux-mêmes présents dans la question.
            # (Correction de fond : ne plus ajouter TOUT le query_expand, ce qui
            #  polluait la requête avec des tokens génériques hors-sujet — ex.
            #  les tokens de prière pour une question sur le jeûne du vendredi.)
            qe = cdef.get("query_expand", []) or []
            qe_fr = [k for k in qe if k and not _AR_RE.search(k)]
            qe_ar = [k for k in qe if k and _AR_RE.search(k)]
            # Un token AR du query_expand est retenu s'il est présent dans la
            # question, OU si un mot-clé FR du query_expand est présent dans la
            # question (le token AR est alors le pendant arabe de ce mot-clé).
            fr_present = any(kw and kw in q_fr for kw in qe_fr)
            for kw in qe_ar:
                kw_norm = _normalize_ar(kw)
                if kw_norm in q_ar or fr_present:
                    out.append(kw_norm)
            # Mots-clés arabes des sous-thèmes présents dans la question.
            for sname, skws in (cdef.get("subtopics") or {}).items():
                if isinstance(skws, dict):
                    skws = skws.get("keywords", skws.get("ar", []))
                for kw in skws:
                    kw_norm = _normalize_ar(kw)
                    if kw_norm and _AR_RE.search(kw_norm) and (kw_norm in q_ar or kw_norm in q_fr):
                        out.append(kw_norm)
        return out

    # ------------------------------------------------------------------ Couche L3 (lexique)
    def _layer3(self, question: str) -> list:
        """Tokens arabes du lexique semi-manuel data/fiqh_lexicon.json.

        Recherche des lemmes français de la question dans l'index inversé ; gère
        aussi les entrées multi-mots (expressions).
        """
        q_lower = (question or "").lower()
        q_norm = q_lower.translate(_ACCENTS)
        out = []
        # 1) Entrées multi-mots (expressions) : recherche de sous-chaîne normalisée.
        for fr_key, ar_values in self.lexicon.items():
            if fr_key.startswith("_") or not isinstance(ar_values, list):
                continue
            key_norm = (fr_key or "").lower().translate(_ACCENTS)
            if key_norm and key_norm in q_norm:
                out.extend(a for a in ar_values if a)
        # 2) Index inversé par lemme (gère pluriels, conjugaisons, flexion légère).
        for lemma in tokenize_fr(question):
            out.extend(self._fr_index.get(lemma, []))
        return out

    # ------------------------------------------------------------------ Cache (disque)
    def _cache_get(self, key: str):
        return self.cache.get(key)

    def _cache_set(self, key: str, tokens: list):
        self.cache[key] = tokens
        try:
            tmp = self.cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.cache_path)
        except OSError:
            pass  # cache best-effort : ne bloque jamais la recherche

    @staticmethod
    def _cache_key(question: str) -> str:
        return _normalize_ar(question.lower()).strip()

    # ------------------------------------------------------------------ Couche L4 (LLM)
    def _llm_translate(self, question: str) -> list:
        """Repli LLM local (Ollama) : traduit les termes de jurisprudence restants.

        Utilise l'API /api/chat (message système séparé), comme query_llm de
        rag_engine. Résultat : liste de tokens arabes normalisés et racinisés.
        """
        try:
            import requests
        except ImportError:
            return []
        if self.llm_client is None:
            self.llm_client = requests
        prompt = _TRANSLATE_PROMPT.format(question=question[:500])
        try:
            r = self.llm_client.post(
                OLLAMA_URL,
                json={
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system",
                         "content": "Tu ne produis que des mots arabes, sans aucune explication."},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "think": False,  # qwen3:1.7b : sinon toute la réponse va dans thinking
                    "options": {"num_predict": 256, "temperature": 0.0, "num_ctx": 4096},
                },
                timeout=120,
            )
            r.raise_for_status()
            content = r.json().get("message", {}).get("content", "")
        except Exception:
            return []
        # Extraction des mots arabes (garde uniquement les tokens arabes).
        return tokenize_ar(content)

    # ------------------------------------------------------------------ Pipeline complet
    def translate(self, question: str, use_llm: bool = False) -> dict:
        """Traduit la question FR en tokens arabes pour la sélection.

        Retourne un dict :
          {tokens: [tokens arabes normalisés+racinisés], source: str,
           coverage: float, layers: {...}, arabic: bool}
        `source` décrit le chemin utilisé : "ar" (question déjà arabe), "lexicon"
        (couvert par L2+L3), "lexicon+llm" (repli L4 utilisé), "lexicon+llm(échec)".
        """
        q = (question or "").strip()
        if not q:
            return {"tokens": [], "source": "empty", "coverage": 0.0, "layers": {}, "arabic": False}

        # L1 — question déjà arabe : pas de traduction nécessaire.
        if is_arabic(q):
            tokens = tokenize_ar(q)
            return {"tokens": tokens, "source": "ar", "coverage": 1.0,
                    "layers": {"L1": tokens}, "arabic": True}

        cache_key = self._cache_key(q)
        cached = self._cache_get(cache_key)
        if cached:
            return {"tokens": list(cached), "source": "cache", "coverage": 1.0,
                    "layers": {"cache": cached}, "arabic": False}

        # L2 + L3 — lexiques config et semi-manuel.
        l2 = self._layer2(q)
        l3 = self._layer3(q)
        tokens = list(dict.fromkeys(l2 + l3))  # union dédupliquée
        layers = {"L2": l2, "L3": l3}

        # Couverture des tokens significatifs français par les lexiques.
        fr_tokens = [t for t in tokenize_fr(q) if t not in _NON_LEXICAL_TOKENS][:MAX_TOKENS]
        covered = [t for t in fr_tokens if self._fr_index.get(t)]
        coverage = (len(covered) / len(fr_tokens)) if fr_tokens else 1.0

        source = "lexicon"
        # NOTE : le repli LLM (L4) est DÉSACTIVÉ par défaut. Le modèle qwen3:1.7b
        # est trop faible pour traduire correctement les termes de jurisprudence
        # (il renvoie des termes génériques/hors-sujet qui empoisonnent la
        # sélection). Les couches L2+L3 (lexiques config + semi-manuel) suffisent
        # pour la sélection sur l'arabe. On ne réactive L4 que si use_llm=True
        # est explicitement demandé ET que la couverture est insuffisante.
        if use_llm and coverage < MIN_COVERAGE:
            llm_tokens = self._llm_translate(q)
            if llm_tokens:
                before = len(tokens)
                tokens = list(dict.fromkeys(tokens + llm_tokens))
                layers["L4"] = llm_tokens
                source = "lexicon+llm"
                # Couverture réévaluée après l'apport du LLM (rapport des tokens arabes).
                coverage = max(coverage, min(1.0, len(llm_tokens) / max(1, len(fr_tokens))))
                if len(tokens) == before:
                    source = "lexicon"
            else:
                source = "lexicon+llm(échec)"

        if tokens:
            self._cache_set(cache_key, tokens)

        return {"tokens": tokens, "source": source, "coverage": round(coverage, 3),
                "layers": layers, "arabic": False}


def translate(question: str, use_llm: bool = False) -> dict:
    """Raccourci fonctionnel (instance partagée légère)."""
    return Translator().translate(question, use_llm=use_llm)


if __name__ == "__main__":
    tests = [
        "Comment faire les ablutions si je n'ai pas d'eau ?",
        "Quelles sont les conditions de validité de l'ablution ?",
        "ما هي شروط صحة الوضوء؟",
        "Comment se fait le lavage rituel après les règles ?",
        "Quel est le montant de la zakat sur l'or ?",
        "Le jeûne du mois de Ramadan est-il obligatoire ?",
    ]
    for t in tests:
        r = translate(t, use_llm=False)
        print(f"\nQ : {t}")
        print(f"   source={r['source']} coverage={r['coverage']} tokens({len(r['tokens'])}) : {' '.join(r['tokens'])}")
