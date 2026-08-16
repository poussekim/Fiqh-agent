#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Collecteur de données pour l'agent de jurisprudence islamique (fiqh).
Source : sunnah.global (Encyclopédie des hadiths prophétiques traduits)
- robots.txt autorise l'indexation
- Contenu bilingue arabe + français, avec authenticité, explication, bénéfices et références

Structure : sections (h2) -> sous-catégories (h3) -> hadiths
Section cible par défaut : "La jurisprudence et son fondement" (fiqh, ~904 hadiths)

Sortie : data/fiqh.db (SQLite)
"""
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

BASE = "https://sunnah.global"
HEADERS = {"User-Agent": "FiqhAgent/1.0 (collecte educative de hadiths)"}
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "fiqh.db")

# Section par défaut : la jurisprudence (fiqh)
DEFAULT_SECTION = "La jurisprudence et son fondement"

# Préfixes de section à nettoyer dans les explications/bénéfices
_PREFIXES = ("Explanation", "Benefits", "الأحكام والفوائد", "فوائد", "الحكم", "شرح", "فائدة")


@dataclass
class Hadith:
    """Un hadith complet (bilingue)."""
    sid: str
    category_id: str
    category_fr: str
    category_ar: str
    section_fr: str
    title_fr: str
    text_fr: str
    text_ar: str
    grading_fr: str
    grading_ar: str
    explanation_fr: str
    explanation_ar: str
    benefits_fr: str
    benefits_ar: str
    references_ar: str
    source_url: str


# ---------------------------------------------------------------- scraping
def _get(url: str, retries: int = 3) -> Optional[BeautifulSoup]:
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=45)
            if r.status_code == 200:
                return BeautifulSoup(r.text, "lxml")
            time.sleep(2 * (i + 1))
        except requests.RequestException:
            time.sleep(2 * (i + 1))
    return None


def _text(soup: BeautifulSoup, selector: str) -> str:
    el = soup.select_one(selector)
    return el.get_text(" ", strip=True) if el else ""


def _clean(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _strip_prefix(s: str) -> str:
    """Enlève le préfixe de titre ('Explanation', 'Benefits', etc.) d'un bloc."""
    s = _clean(s)
    for p in _PREFIXES:
        if s.startswith(p):
            return s[len(p):].strip()
    return s


# ---------------------------------------------------------------- catégories
def _clean_title(t: str) -> str:
    """Enlève le compteur parasite '[904]' en fin de titre."""
    return re.sub(r"\s*\[\d+\]\s*$", "", _clean(t))


def get_sections() -> List[dict]:
    """Retourne les grandes sections (h2) avec leurs sous-catégories (h3)."""
    soup = _get(f"{BASE}/hadeeth/fr/categories")
    sections: List[dict] = []
    if not soup:
        return sections
    main = soup.select_one("main") or soup
    current = None
    for el in main.find_all(["h2", "h3"]):
        title = _clean_title(el.get_text(" ", strip=True))
        if not title:
            continue
        if el.name == "h2":
            current = {"title": title, "subcats": []}
            sections.append(current)
        elif el.name == "h3" and current is not None:
            a = el.find("a", href=re.compile(r"/category/(\d+)"))
            if a:
                m = re.search(r"/category/(\d+)", a.get("href"))
                current["subcats"].append({"id": m.group(1), "fr": _clean_title(a.get_text(" ", strip=True))})
    return sections


def get_category_hadith_ids(cat_id: str) -> List[str]:
    """Liste des IDs des hadiths d'une catégorie (page FR)."""
    ids: List[str] = []
    soup = _get(f"{BASE}/hadeeth/fr/category/{cat_id}")
    if not soup:
        return ids
    for a in soup.select("a[href*='/hadeeth/fr/show/']"):
        m = re.search(r"/show/(\d+)", a.get("href", ""))
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    return ids


# ---------------------------------------------------------------- parsing
def parse_hadith_page(soup: BeautifulSoup, url: str, category: dict, section: str) -> Hadith:
    """Extrait les champs d'une page hadith (FR)."""
    title_fr = _clean(_text(soup, "h1"))
    text_fr = _clean(_text(soup, "div.hadeeth-text"))
    grading_fr = _clean(_text(soup, "div.hadeeth-grade"))
    explanation_fr = _strip_prefix(_text(soup, "div.hadeeth-explanation"))
    benefits_fr = _strip_prefix(_text(soup, "div.hadeeth-benefits"))
    references_ar = _clean(_text(soup, "div.hadeeth-references"))
    return Hadith(
        sid=url.rstrip("/").split("/")[-1],
        category_id=str(category.get("id", "")),
        category_fr=category.get("fr", ""),
        category_ar=category.get("ar", ""),
        section_fr=section,
        title_fr=title_fr,
        text_fr=text_fr,
        text_ar="",
        grading_fr=grading_fr,
        grading_ar="",
        explanation_fr=explanation_fr,
        explanation_ar="",
        benefits_fr=benefits_fr,
        benefits_ar="",
        references_ar=references_ar,
        source_url=url,
    )


def complete_ar(h: Hadith, sid: str):
    """Complète les champs arabes depuis la page AR."""
    soup = _get(f"{BASE}/hadeeth/ar/show/{sid}")
    if not soup:
        return h
    h.text_ar = _clean(_text(soup, "div.hadeeth-text"))
    h.grading_ar = _clean(_text(soup, "div.hadeeth-grade"))
    h.explanation_ar = _strip_prefix(_text(soup, "div.hadeeth-explanation"))
    h.benefits_ar = _strip_prefix(_text(soup, "div.hadeeth-benefits"))
    ar_refs = _clean(_text(soup, "div.hadeeth-references"))
    if ar_refs:
        h.references_ar = ar_refs
    return h


# ---------------------------------------------------------------- base SQLite
def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS hadiths (
            sid TEXT PRIMARY KEY,
            category_id TEXT,
            category_fr TEXT,
            category_ar TEXT,
            section_fr TEXT,
            title_fr TEXT,
            text_fr TEXT,
            text_ar TEXT,
            grading_fr TEXT,
            grading_ar TEXT,
            explanation_fr TEXT,
            explanation_ar TEXT,
            benefits_fr TEXT,
            benefits_ar TEXT,
            references_ar TEXT,
            source_url TEXT,
            collected_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS selected (
            sid TEXT PRIMARY KEY REFERENCES hadiths(sid)
        );
    """)
    con.commit()
    return con


def hadith_exists(con, sid: str) -> bool:
    return con.execute("SELECT 1 FROM hadiths WHERE sid=?", (sid,)).fetchone() is not None


def save(con, h: Hadith):
    con.execute("""INSERT OR REPLACE INTO hadiths
        (sid, category_id, category_fr, category_ar, section_fr, title_fr, text_fr, text_ar,
         grading_fr, grading_ar, explanation_fr, explanation_ar, benefits_fr, benefits_ar,
         references_ar, source_url)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (h.sid, h.category_id, h.category_fr, h.category_ar, h.section_fr, h.title_fr, h.text_fr,
         h.text_ar, h.grading_fr, h.grading_ar, h.explanation_fr, h.explanation_ar,
         h.benefits_fr, h.benefits_ar, h.references_ar, h.source_url))
    con.commit()


def main():
    con = init_db()
    sections = get_sections()
    print(f"{len(sections)} sections trouvées")
    target = None
    for s in sections:
        print(f"  {s['title']} : {len(s['subcats'])} sous-catégories")
        if s["title"] == DEFAULT_SECTION:
            target = s
    if target is None:
        print("Section cible introuvable, on prend tout.")
        target = {"title": "Tout", "subcats": [c for s in sections for c in s["subcats"]]}

    total = 0
    skipped = 0
    for c in target["subcats"]:
        ids = get_category_hadith_ids(c["id"])
        for sid in ids:
            if hadith_exists(con, sid):
                skipped += 1
                continue
            url = f"{BASE}/hadeeth/fr/show/{sid}"
            soup = _get(url)
            if not soup:
                continue
            h = parse_hadith_page(soup, url, c, target["title"])
            complete_ar(h, sid)
            save(con, h)
            total += 1
            time.sleep(0.25)
        print(f"  [{c['id']}] {c['fr']} : {len(ids)} hadiths (total {total}, skippés {skipped})")

    print(f"\nTerminé : {total} nouveaux hadiths, {skipped} déjà présents -> {DB_PATH}")
    con.close()


if __name__ == "__main__":
    import functools
    print = functools.partial(print, flush=True)
    main()
