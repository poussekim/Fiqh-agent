#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Moteur RAG de l'agent de jurisprudence islamique (fiqh).
- Charge les hadiths autorisés (table `selected`) depuis data/fiqh.db
- Les indexe avec un modèle d'embeddings multilingue (arabe + français)
- Recherche les hadiths pertinents pour une question (FAISS + BM25)
- Construit un prompt pour le LLM local (Ollama) avec les seuls hadiths sélectionnés

Le comportement par thème est DÉCLARATIF : il vit dans data/fiqh_topics.json.
Aucune catégorie (wudu, ghusl, prière, jeûne…) n'est codée en dur dans le code.
Ajoutez/modifiez un thème dans ce JSON pour étendre l'agent, sans toucher au code.
"""
import hashlib
import json
import os
import re
import sqlite3
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from translator import translate as _translate_fr_ar

# CPU uniquement : la GPU MX350 n'est pas compatible avec les kernels torch installés.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "fiqh.db")
TOPICS_PATH = os.path.join(BASE_DIR, "data", "fiqh_topics.json")
INDEX_PATH = os.path.join(BASE_DIR, "data", "index.npy")
META_PATH = os.path.join(BASE_DIR, "data", "meta.json")
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
EMBED_DIM = 384

# ---------------------------------------------------------------------- Verrou de l'index
# Protège la construction de l'index contre les accès concurrents (Flask est
# multi-thread) : deux requêtes simultanées ne peuvent plus se télescoper sur
# `self.embedder` (réécriture pendant la lecture) ni sur l'index disque.
_INDEX_LOCK = threading.Lock()


def _sel_signature(con: sqlite3.Connection) -> str:
    """Signature stable de la sélection courante (liste ordonnée des sid autorisés).

    Sert de clé de cache : si la sélection change, la signature change et l'index
    disque est reconstruit automatiquement. Déterministe (tri des sid).
    """
    rows = con.execute("SELECT sid FROM selected ORDER BY sid").fetchall()
    return hashlib.sha256(",".join(str(r["sid"]) for r in rows).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------- Config déclarative
def load_topics(path: str = TOPICS_PATH) -> dict:
    """Charge la configuration déclarative des thèmes (data/fiqh_topics.json)."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cats = cfg.get("categories", {})
    # Normalisation : les listes de mots-clés deviennent des sets de tokens normalisés,
    # et les sous-thèmes des dicts {nom -> mots-clés tokens}.
    # Les clés de catégorie préfixées par « _ » (ex. « _exemple_pour_ajouter_d_autres_categories »)
    # sont de la documentation/des exemples : elles ne sont PAS des catégories actives.
    for cname in [k for k in cats if k.startswith("_")]:
        del cats[cname]
    for cname, cdef in cats.items():
        cdef.setdefault("subtopics", {})
        cdef["_detect_fr"] = _tok_set(cdef.get("detect_fr", []))
        cdef["_detect_ar"] = _tok_set(cdef.get("detect_ar", []))
        cdef["_expand"] = _tok_list(cdef.get("query_expand", []))
        for sname, kws in list(cdef.get("subtopics", {}).items()):
            cdef["subtopics"][sname] = _tok_list(kws)
    return cfg


def _tok_set(kws) -> set:
    return set(_tok_list(kws))


def _tok_list(kws) -> List[str]:
    """Normalise une liste de mots-clés : lowercase, accents FR, diacritiques AR."""
    out = []
    for k in kws or []:
        k = (k or "").strip()
        if not k:
            continue
        k = k.lower().translate(_ACCENTS)
        k = re.sub(_AR_DIACRITICS, "", k)
        out.append(k)
    return out


def _norm_key(s: str) -> str:
    """Normalise une chaîne pour comparaison de catégories : lowercase, accents FR, diacritiques AR."""
    s = (s or "").lower().translate(_ACCENTS)
    return re.sub(_AR_DIACRITICS, "", s)


def _cat_matches_config(cat_db: str, key_norm: str) -> bool:
    """True si la catégorie DB `cat_db` appartient à la catégorie config normalisée `key_norm`.

    Règles, par ordre de priorité :
      1) égalité exacte normalisée (ex. « La Priere » vs « La prière ») ;
      2) inclusion de sous-chaîne dans un sens ou l'autre (longueur min. 5) ;
      3) tous les tokens significatifs (FR+AR normalisés, stopwords retirés) de la
         clé config présents dans la catégorie DB (ex. « La Priere » → token 'priere'
         présent dans « L'appel à la prière (Al Adhân)… », « Les conditions de la
         prière », « La prière surérogatoire… », …).
    """
    if not cat_db:
        return False
    db_norm = _norm_key(cat_db)
    if db_norm == key_norm:
        return True
    if len(key_norm) >= 5 and (key_norm in db_norm or db_norm in key_norm):
        return True
    key_toks = tokenize(key_norm)
    if not key_toks:
        return False
    db_toks = set(tokenize(db_norm))
    return all(t in db_toks for t in key_toks)


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def selected_hadiths(con: sqlite3.Connection) -> List[dict]:
    """Retourne les hadiths marqués comme autorisés (table selected)."""
    rows = con.execute("""
        SELECT h.* FROM hadiths h
        JOIN selected s ON s.sid = h.sid
        ORDER BY h.category_fr, h.sid
    """).fetchall()
    return [dict(r) for r in rows]


def _content(h: dict) -> str:
    """Texte ARABE UNIQUEMENT, à indexer (directive : sélection/classement sur le texte arabe).

    La version française (title_fr / text_fr) n'est JAMAIS indexée : elle servirait
    uniquement à la restitution bilingue dans le prompt LLM, et sa présence dans
    l'index ferait remonter des hadiths par leur traduction (contamination FR).
    """
    return h.get("text_ar", "") or ""


def _content_full(h: dict) -> str:
    """Texte complet (arabe + français) — usage diagnostic uniquement (scripts de test)."""
    parts = [h.get("text_ar", ""), h.get("category_fr", ""), h.get("title_fr", ""), h.get("text_fr", "")]
    return "\n".join(p for p in parts if p)


# ---------------------------------------------------------------- Analyse de texte (FR + AR)
_AR_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u06E0-\u06E4]")

def _normalize_ar(text: str) -> str:
    """Normalise l'arabe : supprime les diacritiques (harakat), normalise alif/ya/ta marbuta."""
    if not text:
        return ""
    t = re.sub(_AR_DIACRITICS, "", text)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ى", "ي").replace("ة", "ه")
    return t


def _stem_ar(w: str) -> str:
    """Stemming arabe léger et idempotent : boucle de préfixes jusqu'à stabilité, puis suffixe."""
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


# --- Stopwords français (mots vides) ---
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


def _stem_fr(w: str) -> str:
    """Stemming français léger et conservateur : pluriel (-s/-es) et 3e pers. pluriel (-ent)."""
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


def tokenize(text: str) -> List[str]:
    """Tokenise FR+AR : normalise (diacritiques AR, accents FR), stemme léger, retire les stopwords FR."""
    text = (text or "").lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\ufdfa", " ")
    text = _normalize_ar(text)
    text = text.translate(_ACCENTS)
    out = []
    for w in re.findall(r"[\w'\-]+", text, flags=re.UNICODE):
        for part in w.split("'"):
            part = part.strip("-")
            if not part:
                continue
            if re.search(r"[\u0600-\u06FF]", part):
                out.append(_stem_ar(part))
            else:
                part = _stem_fr(part)
                if part and part not in _FR_STOP:
                    out.append(part)
    return out


class RagEngine:
    def __init__(self, model_name: str = MODEL_NAME):
        # CHARGEMENT RÉELLEMENT DIFFÉRÉ : le SentenceTransformer (~30-45 s sur CPU)
        # n'est PAS chargé ici. Il est construit paresseusement dans load(), sous
        # _MODEL_LOCK, au premier besoin réel (une sélection existe). Avant cette
        # correction, __init__ chargeait le modèle immédiatement : le premier appel
        # à get_engine() gelait le serveur (mono-thread) pendant 30-45 s, et même
        # les requêtes sans sélection (qui n'ont pas besoin du modèle) subissaient
        # ce gel. Voir get_engine() dans web_app.py.
        self.model = None
        self.embedder = None
        self.topics = load_topics()

    def _build_index(self, hadiths: List[dict]):
        """Crée l'index hybride : embeddings FAISS + BM25 (lexical, ARABE uniquement).

        Les embeddings sont SAUVEGARDÉS sur disque (data/index.npy) avec un méta
        fichier contenant la signature de sélection : recharger le même corpus
        après redémarrage ne réencode plus les hadiths (gain majeur sur CPU).
        """
        import faiss
        if not hadiths:
            self.embedder = None
            return
        texts = [_content(h) for h in hadiths]
        # Signature de sélection pour l'invalidation du cache disque.
        try:
            con = _connect()
            sig = _sel_signature(con)
            con.close()
        except Exception:
            sig = ""
        # --- 1) Index sémantique (FAISS, cosinus) ---
        vecs = None
        try:
            # Réutilise le cache disque si la sélection n'a pas changé.
            if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
                with open(META_PATH, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("signature") == sig:
                    vecs = np.load(INDEX_PATH)
        except Exception:
            vecs = None
        if vecs is None:
            vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                     show_progress_bar=False, convert_to_numpy=True)
            try:
                np.save(INDEX_PATH, vecs)
                with open(META_PATH, "w", encoding="utf-8") as f:
                    json.dump({"signature": sig, "n": len(vecs)}, f)
            except OSError:
                pass  # cache best-effort
        index = faiss.IndexFlatIP(EMBED_DIM)
        index.add(np.ascontiguousarray(vecs, dtype=np.float32))
        # --- 2) Index lexical (BM25 sur tokens FR+AR normalisés) ---
        tok_docs = [tokenize(t) for t in texts]
        bm25 = BM25Okapi(tok_docs)
        self.embedder = {"index": index, "hadiths": hadiths, "bm25": bm25, "texts": texts,
                         "tok_docs": tok_docs, "cats": [h.get("category_fr", "") for h in hadiths],
                         "vecs": np.ascontiguousarray(vecs, dtype=np.float32)}

    def load(self, rebuild: bool = False) -> int:
        """Charge les hadiths autorisés et construit/recharge l'index. Retourne le nombre de hadiths indexés.

        `rebuild=True` force la reconstruction complète (ignorer l'index en mémoire).
        La reconstruction est protégée par un verrou global (Flask multi-thread) et
        le cache disque (signature de sélection) évite de réencoder le corpus.
        """
        con = _connect()
        hadiths = selected_hadiths(con)
        sig = _sel_signature(con)
        con.close()
        if not hadiths:
            self.embedder = None
            return 0
        with _INDEX_LOCK:
            if not rebuild and self.embedder is not None and self.embedder.get("signature") == sig:
                # Index déjà en mémoire pour cette sélection : rien à refaire.
                return len(hadiths)
            # --- CORRECTIF get_engine() : charger le SentenceTransformer UNE fois,
            # sous verrou, avant tout encodage. Avant ce correctif, self.model restait
            # None (le commentaire « chargement différé » n'était jamais suivi d'un
            # chargement réel) : _build_index() et search() appelaient
            # self.model.encode() sur None -> AttributeError. Le cache disque masquait
            # le bug tant que la sélection ne changeait pas, mais toute nouvelle
            # question (encodage dans search()) crashait. ---
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(MODEL_NAME)
            self._build_index(hadiths)
            self.embedder["signature"] = sig
        return len(hadiths)

    # --- Paramètres de la fusion hybride ---
    HYBRID_POOL = 60    # taille du pool candidat pris à chaque méthode
    W_BM = 0.6          # poids lexical (BM25) dans la combinaison
    W_SEM = 1.0         # poids sémantique (FAISS) dans la combinaison
    # Seuil de pertinence : cosinus absolu minimal du meilleur candidat sous lequel
    # AUCUN hadith n'est retourné (le LLM répondra honnêtement qu'il n'y a pas de
    # hadith pertinent). Calibré sur mesures réelles (901 hadiths) :
    #   - questions pertinentes (fiqh) : cosinus ≥ 0.91
    #   - questions hors-sujet          : cosinus ≤ 0.55
    # Un seuil de 0.60 sépare proprement les deux groupes avec une marge confortable.
    SEM_MIN_COSINE = 0.60

    # ------------------------------------------------------------- Détection de thème
    def _detect_topic(self, question: str) -> Optional[dict]:
        """Détecte le thème (catégorie de fiqh) de la question à partir de la config.

        Retourne le dict de catégorie correspondant, ou None si aucune catégorie
        n'est reconnue (recherche ouverte sur tout le corpus).
        """
        q = (question or "").lower().translate(_ACCENTS)
        qa = _normalize_ar(question or "")
        for cname, cdef in self.topics.get("categories", {}).items():
            if any(kw in q for kw in cdef.get("_detect_fr", set())) or \
               any(kw in qa for kw in cdef.get("_detect_ar", set())):
                return cdef
        return None

    # ------------------------------------------------------------- Sous-thèmes
    def _detect_subtopic(self, question: str, cdef: dict,
                         extra_ar: Optional[List[str]] = None) -> Optional[str]:
        """Détecte le sous-thème (ex. wudu vs ghusl) de la question dans une catégorie.

        Chaque sous-thème a ses mots-clés discriminants. Retourne le nom du
        sous-thème le plus fortement présent, ou None.

        `extra_ar` : tokens arabes issus de la traduction FR→AR (directive
        « arabe d'abord »). Un mot-clé présent dans ces tokens compte comme une
        occurrence arabe (score 2), même si la question brute est en français —
        c'est ce qui permet à « Quelles sont les conditions de l'ablution ? »
        de détecter le sous-thème wudu via sa traduction.
        """
        q = (question or "").lower().translate(_ACCENTS)
        qa = _normalize_ar(question or "")
        extra = set(extra_ar or [])
        best_name, best_score = None, 0
        for sname, kws in cdef.get("subtopics", {}).items():
            score = 0
            for kw in kws:
                if kw in qa or any(kw in t for t in extra):
                    score += 2
                elif kw in q:
                    score += 1
            if score > best_score:
                best_name, best_score = sname, score
        return best_name if best_score > 0 else None

    def _topic_signature(self, h: dict, cdef: dict) -> Dict[str, int]:
        """Signature thématique d'un hadith : nombre de mots-clés de chaque sous-thème présents.

        Retourne {nom_sous_thème: compte} pour la catégorie `cdef`.
        L'arabe (texte authentique du hadith) compte DOUBLE par rapport au français :
        la sélection doit refléter la teneur arabe des hadiths.
        """
        ar = _normalize_ar(str(h.get("text_ar", "") or ""))
        fr = (str(h.get("title_fr", "") or "") + " " + str(h.get("text_fr", "") or "")).lower()
        fr = fr.translate(_ACCENTS)
        sig = {}
        for sname, kws in cdef.get("subtopics", {}).items():
            cnt = sum((2 if kw in ar else 0) + (1 if kw in fr else 0) for kw in kws)
            if cnt:
                sig[sname] = cnt
        return sig

    def _subtopic_boost(self, hadiths: List[dict], q_sub: Optional[str], cdef: dict) -> List[float]:
        """Alignement sous-thème : bonus +1 par terme du sous-thème détecté présent dans le hadith,
        pénalité -1 par terme des sous-thèmes concurrents de la même catégorie.

        Retourne des comptes BRUTS (entiers) ; la pondération « alpha » de la config
        est appliquée dans search() (sc += alpha * boost)."""
        boosts = [0.0] * len(hadiths)
        if not q_sub or not cdef.get("subtopics"):
            return boosts
        others = [s for s in cdef["subtopics"] if s != q_sub]
        for i, h in enumerate(hadiths):
            sig = self._topic_signature(h, cdef)
            boosts[i] = float(sig.get(q_sub, 0) - sum(sig.get(o, 0) for o in others))
        return boosts

    # ------------------------------------------------------------- Recherche
    def search(self, question: str, k: int = 5, with_score_breakdown: bool = False):
        """Recherche hybride générique pilotée par la configuration (data/fiqh_topics.json).

        DIRECTIVE ARABE D'ABORD : la question (FR ou AR) est traduite en tokens arabes
        (translator.py, couches L1→L4) AVANT toute sélection. FAISS et BM25 ne voient
        que des tokens arabes ; le français n'intervient qu'à la restitution.

        - Détecte le thème (catégorie) et le sous-thème de la question via les mots-clés de config.
        - Pool candidat : top-N sémantiques (FAISS) ∪ top-N lexicaux (BM25) ; restreint à la
          catégorie détectée si la config le demande (per_category_restrict).
        - Score final : sémantique normalisée + W_BM * BM25 normalisé + alignement sous-thème.
        """
        if self.embedder is None:
            return []
        n = len(self.embedder["hadiths"])
        pool = min(self.HYBRID_POOL, n)

        # --- Traduction FR→AR (arabe d'abord) ---
        tr = _translate_fr_ar(question)
        ar_tokens = tr.get("tokens") or []
        if tr.get("arabic"):
            # Question déjà en arabe : on encode la formulation naturelle originale
            # (meilleure représentation sémantique FAISS que les tiges collées).
            ar_query = (question or "").strip()
        else:
            # Question FR : la version arabe = tokens traduits (arabe d'abord).
            ar_query = " ".join(ar_tokens) if ar_tokens else (question or "")

        cdef = self._detect_topic(question)
        cname = next((cn for cn, cd in self.topics.get("categories", {}).items() if cd is cdef), None)
        # `extra_ar` : tokens traduits — permet au sous-thème d'être détecté même
        # quand la question est en français (ex. « ablution » → وضو / وضوء / توضا).
        q_sub = self._detect_subtopic(question, cdef, extra_ar=ar_tokens) if cdef else None

        # --- Pool candidat : fusion des top-N FAISS et top-N BM25 ---
        # Le pooling et le scoring portent sur l'ARABE (tokens traduits + texte AR des hadiths).
        qv = self.model.encode([ar_query], normalize_embeddings=True, convert_to_numpy=True)
        sem_scores, sem_idx = self.embedder["index"].search(
            np.ascontiguousarray(qv, dtype=np.float32), pool)
        sem_top = set(sem_idx[0].tolist())

        tok_q = tokenize(ar_query) or tokenize(question)
        if cdef:
            tok_q += cdef.get("_expand", [])
        bm_scores = self.embedder["bm25"].get_scores(tok_q)
        bm_top = set(np.argsort(bm_scores)[::-1][:pool].tolist())

        cand = sem_top | bm_top
        if cdef and cdef.get("per_category_restrict", True):
            # Mapping multi-catégories : une catégorie de la config peut couvrir
            # PLUSIEURS catégories du corpus. Ex. « La Priere » (config) recouvre
            # « La prière », « L'appel à la prière (Al Adhân)… », « La description
            # de la prière », « Les conditions de la prière », « La prière
            # surérogatoire… », etc. On retient un hadith si sa catégorie DB
            # correspond à la catégorie config par :
            #   1) égalité exacte normalisée, 2) inclusion de sous-chaîne dans un
            #      sens ou l'autre, 3) inclusion de tous les tokens significatifs
            #      de la clé config dans la catégorie DB (tokenize FR+AR).
            key_norm = _norm_key(cname or "")
            cand = {i for i in cand
                    if _cat_matches_config(self.embedder["cats"][i] or "", key_norm)}

        # --- Scores sémantiques (cosinus normalisés) ---
        sem_all = qv @ self.embedder["vecs"].T
        sem_all = sem_all[0] if sem_all.ndim == 2 else sem_all

        # --- Scores BM25 normalisés par max ---
        bm_max = bm_scores.max() if len(bm_scores) else 0.0
        bm_norm = (bm_scores / bm_max) if bm_max > 0 else bm_scores

        # --- Score combiné + alignement sous-thème ---
        cand = sorted(cand)
        if not cand:
            return []
        cs = {i: float(sem_all[i]) for i in cand}
        smax = max(cs.values()) if cs else 1.0
        # Pondération « alpha » du boost sous-thème, lue dans la config.
        # Priorité : valeur de la catégorie, sinon valeur racine du JSON (défaut 0.25).
        # alpha = 0 désactive l'alignement sous-thème ; alpha = 1.0 = boost brut.
        alpha = float(cdef.get("alpha", self.topics.get("alpha", 0.25))) if cdef else 0.0
        boosts = self._subtopic_boost([self.embedder["hadiths"][i] for i in cand], q_sub, cdef) if cdef else None
        combined = {}
        for idx, i in enumerate(cand):
            sc = (self.W_SEM * cs[i] / smax) + (self.W_BM * float(bm_norm[i]))
            if boosts is not None:
                sc += alpha * boosts[idx]
            combined[i] = sc

        ordered = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)[:k]
        results = []
        for i, score in ordered:
            h = self.embedder["hadiths"][i]
            results.append((h, round(float(score), 4)))

        # --- Garde-fou de pertinence (correction de fond) ---
        # Le score combiné est normalisé relativement au meilleur candidat du pool,
        # donc il n'est PAS comparable entre questions. On s'appuie donc sur le
        # COSINUS ABSOLU (sémantique pure, comparable) : si le meilleur candidat
        # est trop éloigné de la question, aucun hadith n'est pertinent → on
        # retourne une liste vide pour que le LLM réponde honnêtement qu'il n'y a
        # pas de hadith pertinent dans la base (au lieu de répondre hors-sujet).
        if results:
            best_abs = max(float(sem_all[i]) for i, _ in ordered)
            if best_abs < self.SEM_MIN_COSINE:
                return []
        return results


# ---------------------------------------------------------------- Raccourci `embedder` (compat.)
def embedder() -> RagEngine:
    """Raccourci : instance RagEngine avec l'index chargé."""
    e = RagEngine()
    e.load()
    return e


def _clip(text: str, limit: int) -> str:
    """Tronque un texte long avec une marque « … » pour ne pas submerger le LLM."""
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def format_hadith_for_prompt(h: dict, score: float) -> str:
    """Formate un hadith pour le prompt du LLM (bilingue), en compactant les longs textes."""
    lines = [
        f"--- Hadith {h.get('sid')} (pertinence {score:.2f}) ---",
        f"Catégorie : {h.get('category_fr', '')}",
        f"Texte AR : {_clip(h.get('text_ar'), 450)}",
        f"Traduction FR : {_clip(h.get('text_fr'), 300)}",
        f"Authenticité : {h.get('grading_fr', '')}",
        f"Explication : {_clip(h.get('explanation_fr', '') or h.get('explanation_ar', ''), 150)}",
        f"Références (NE PAS RECOPIER — sert uniquement à remplir la parenthèse des Preuves) : "
        f"{_clip(h.get('references_ar', '') or '(non fournie)', 120)}",
    ]
    return "\n".join(lines)


SYSTEM_PROMPT = """\
Tu es un savant de jurisprudence islamique (fiqh). Réponds UNIQUEMENT à partir des hadiths fournis.

RÈGLE ABSOLUE (non-négociable) :
- Si AUCUN hadith fourni ne répond réellement à la question, dis exactement :
  « Aucun hadith de la base ne traite de cette question précise. »
- N'invente JAMAIS un hadith, une référence, un numéro, un détail ou un chiffre.
  Toute affirmation que tu écris DOIT être directement tirée d'un hadith fourni.
  Si un fait n'est pas dans les hadiths fournis, tu ne l'écris PAS.
- Un hadith n'est pertinent QUE s'il traite réellement du sujet demandé.
  Un hadith sur la prière ne répond PAS à une question sur le jeûne.
- IGNORE tout hadith hors-sujet : ne le cite pas, ne l'utilise pas, ne t'en inspire pas.
- Ne généralise JAMAIS un hadith au-delà de ce qu'il dit. Ex. : si un hadith parle
  d'un jeûne spécifique, ne prétends pas qu'il décrit une règle générale.

MÉTHODE :
1. Le hadith n°1 (le plus pertinent) est ta base principale.
2. Si le hadith n°1 ne traite pas du sujet demandé, applique la RÈGLE ABSOLUE.
3. Si aucun hadith pertinent ne reste, applique la RÈGLE ABSOLUE.

FORMAT OBLIGATOIRE (dans cet ordre) :
## الإجابة بالعربية
(réponse en arabe)
## Réponse en français
(réponse en français)
## الأدلة — Preuves utilisées
- Hadith n°<sid> : ce qu'il apporte, en une phrase.

RÈGLES :
1. Réponds en français dans la section « Réponse en français ».
2. Ne recopie JAMAIS le texte d'un hadith. Synthèse et reformulation.
3. Une puce = un hadith.
4. Si aucun hadith ne répond, dis-le honnêtement dans les deux langues.
5. Sois concis : 4-6 lignes par section.
6. Chaque affirmation de ta réponse doit correspondre à un élément présent dans
   les hadiths fournis. Si tu n'es pas sûr, ne l'affirme pas."""


def build_prompt(question: str, results: List[Tuple[dict, float]]) -> str:
    """Construit le message utilisateur avec les seuls hadiths autorisés (le message système
    est dans SYSTEM_PROMPT, envoyé via l'API /api/chat d'Ollama).

    Le prompt LLM est volontairement LIMITÉ aux 2 hadiths les plus pertinents : au-delà,
    la taille du prompt explose, la génération dépasse la latence acceptable sur CPU,
    et qwen3:1.7b a tendance à halluciner quand on lui donne plusieurs hadiths sur des
    aspects différents du même sujet (jeûne, prière, retraite spirituelle)."""
    results = results[:2]  # borne stricte : jamais plus de 2 hadiths dans le prompt LLM
    if not results:
        return (
            f"Question : {question}\n\n"
            "Aucun hadith autorisé ne correspond à cette question pour le moment. "
            "Explique quels hadiths seraient nécessaires et quelles catégories tu recommandes d'activer."
        )
    context = "\n\n".join(format_hadith_for_prompt(h, s) for h, s in results)
    return (
        f"Question : {question}\n\n"
        f"Hadiths autorisés pertinents (classés par pertinence décroissante) :\n\n{context}\n\n"
        "Réponds à la question en te basant UNIQUEMENT sur ces hadiths. "
        "Si un hadith ne traite pas du sujet demandé, ignore-le. "
        "Si aucun hadith ne répond à la question, dis-le honnêtement.\n"
        "Structure OBLIGATOIRE, dans cet ordre :\n"
        "## الإجابة بالعربية\n"
        "## Réponse en français\n"
        "## الأدلة — Preuves utilisées\n"
        "Commence directement par la section « ## الإجابة بالعربية », sans préambule."
    )


# ---------------------------------------------------------------- LLM local (Ollama)
# Paramètres de génération déterministes (A1) et économes (B2) :
#   temperature=0.0 + seed fixe  -> une même question produit toujours la même réponse
#   num_ctx = 8192 -> le prompt complet (jusqu'à ~4500 tokens) tient SANS troncature :
#   Ollama 0.32.x tronque tout prompt > num_ctx/2 (log « truncating input prompt »),
#   ce qui cassait à la fois le déterminisme et la réponse (hadiths perdus).
#   num_predict borné (150)      -> pas de génération sans fin (dominante de latence) ;
#                                  ~100-120 tokens suffisent (stop naturel mesuré sur
#                                  qwen3:1.7b à 60-120 ms/tok CPU → objectif < 15 s) ;
#                                  150 < 200 évite ~50 tokens de génération inutile
#                                  (≈ 3-6 s de latence gagnés sur CPU)
#   keep_alive="5m"              -> le modèle reste chargé en RAM entre les requêtes
LLM_TEMPERATURE = 0.0
LLM_SEED = 20240809
LLM_NUM_CTX = 8192
LLM_NUM_PREDICT = 150
# Greedy decoding strict (A1 final) : Ollama 0.32.x ne garantit PAS le déterminisme
# avec temperature=0 + seed seul ; top_k=1 + top_p=1 + min_p=0 rend la génération
# strictement déterministe (vérifié par test d'isolation).
# repeat_penalty=1.3 : élimine la boucle de répétition observée sur qwen3:1.7b
# (le modèle se répétait en boucle sur les hadiths) SANS coût de latence mesurable
# (21.2 s vs 22.9 s en test d'isolation). top_k=1 + repeat_penalty>1 reste déterministe.
LLM_TOP_K = 1
LLM_TOP_P = 1
LLM_REPEAT_PENALTY = 1.3
LLM_MIN_P = 0.0
LLM_KEEP_ALIVE = "5m"


def query_llm(prompt: str, model: str = "qwen3:1.7b", url: str = "http://localhost:11434/api/chat",
              max_tokens: int = LLM_NUM_PREDICT, system: str = SYSTEM_PROMPT,
              temperature: float = LLM_TEMPERATURE, seed: int = LLM_SEED,
              num_ctx: int = LLM_NUM_CTX, keep_alive: str = LLM_KEEP_ALIVE,
              top_k: int = LLM_TOP_K, top_p: float = LLM_TOP_P,
              repeat_penalty: float = LLM_REPEAT_PENALTY, min_p: float = LLM_MIN_P) -> str:
    """Interroge un LLM local via Ollama (API chat, message système séparé — compatible CPU).

    Le mode thinking de Qwen3 est désactivé via `think: false` (top-level, tel que
    documenté par Ollama) : le modèle répond directement dans `message.content`
    (sinon qwen3:1.7b met tout dans `message.thinking` et laisse `content` vide).

    PAS DE WARMUP (exigence utilisateur) : suppression du warmup paresseux par
    prompt ET du warmup global de chargement. Coût réseau minimal, chaque requête
    est traitée telle quelle — la latence est laissée au modèle (keep_alive="5m"
    garde le modèle en RAM entre requêtes).
    """
    return _requests_post_chat(model, url, system, prompt, max_tokens, temperature,
                               seed, num_ctx, keep_alive, top_k, top_p,
                               repeat_penalty, min_p)


def _requests_post_chat(model, url, system, prompt, num_predict, temperature, seed,
                        num_ctx, keep_alive, top_k, top_p, repeat_penalty, min_p) -> str:
    """POST /api/chat (Ollama) avec les options greedy.

    `think: false` au niveau TOP-LEVEL du payload : pour les modèles Qwen3, c'est
    le seul emplacement documenté qui désactive réellement le mode thinking.
    (Placé dans `options` ou dans le message, il est ignoré — vérifié en test.)
    """
    import requests
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {"num_predict": num_predict, "temperature": temperature,
                    "num_ctx": num_ctx, "seed": seed, "top_k": top_k, "top_p": top_p,
                    "repeat_penalty": repeat_penalty, "min_p": min_p},
    }
    r = requests.post(url, json=payload, timeout=900)
    r.raise_for_status()
    return r.json().get("message", {}).get("content", "")


def answer(question: str, k: int = 5, llm_model: str = "qwen3:1.7b", use_llm: bool = True) -> dict:
    """Pipeline complet : recherche + (option) génération LLM."""
    engine = RagEngine()
    n = engine.load()
    # Traduction FR→AR : la sélection se fait TOUJOURS sur l'arabe.
    tr = _translate_fr_ar(question)
    results = engine.search(question, k=k)
    prompt = build_prompt(question, results)
    response = query_llm(prompt, model=llm_model) if use_llm else None
    return {
        "question": question,
        "hadiths_indexed": n,
        "translation": {"source": tr.get("source"), "coverage": tr.get("coverage"),
                        "tokens": tr.get("tokens")},
        "retrieved": [{"sid": h["sid"], "score": s, "category": h.get("category_fr", ""),
                       "title": h.get("title_fr", ""), "references": h.get("references_ar", "")}
                      for h, s in results],
        "prompt": prompt,
        "response": response,
    }


if __name__ == "__main__":
    import json
    q = "Comment faire les ablutions avant la prière ?"
    out = answer(q, use_llm=False)
    print(f"Hadiths indexés : {out['hadiths_indexed']}")
    for r in out["retrieved"]:
        print(f"\n- [{r['score']:.2f}] {r['title']} (réf: {r['references']})")
