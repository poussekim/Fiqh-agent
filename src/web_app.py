#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interface web de l'agent de jurisprudence (fiqh).
- Sélection des hadiths autorisés (cases à cocher, filtres par catégorie/recherche)
- Pose de questions avec réponse RAG basée sur les hadiths autorisés uniquement
"""
import os
import sqlite3
import threading
from flask import Flask, jsonify, render_template_string, request

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from rag_engine import RagEngine, build_prompt, query_llm, _connect
from deepseek_agent import (agent_answer, api_available,
                            CANDIDATE_POOL, DEEPSEEK_MODEL,
                            DEEPSEEK_THINKING, DEEPSEEK_REASONING_EFFORT)

app = Flask(__name__)

# Pipeline agentique : la sélection des hadiths est déléguée à
# `agent_answer()` (deepseek_agent.py), qui est SANS ÉTAT (stateless) — il
# reçoit l'engine déjà chargé et retourne un dict JSON. La clé API n'est
# JAMAIS stockée ici : elle est lue depuis l'environnement (DEEPSEEK_API_KEY),
# configurée dans .env (non commité) par l'utilisateur.
def run_agent(question, engine, model=None, pool_size=None):
    """Wrapper du pipeline agentique : appel `agent_answer` + normalisation
    du retour (compatibilité des noms de clés avec l'UI/les tests).

    Retourne un dict JSON. `model=None` → modèle DeepSeek configuré (.env).
    `pool_size=None` → CANDIDATE_POOL (60). Jamais d'exception : tout échec
    est retourné sous forme {'error': …} pour l'affichage UI.
    """
    kw = {"question": question, "engine": engine}
    if model:
        kw["model"] = model
    if pool_size:
        kw["pool_size"] = pool_size
    try:
        res = agent_answer(**kw)
    except Exception as e:
        return {"error": f"Erreur pipeline agentique : {e}",
                "question": question}
    # Normalisation : l'UI/les tests attendent "selected_indexed" et "retrieved"
    # (compat /api/ask) ; agent_answer renvoie "hadiths_indexed" et "pool".
    out = dict(res)
    out.setdefault("selected_indexed", res.get("hadiths_indexed", 0))
    out.setdefault("retrieved", res.get("pool", []))
    # Le repli automatique Ollama a été supprimé : le mode agentique utilise
    # toujours DeepSeek (l'utilisateur choisit explicitement le LLM dans l'UI).
    out.setdefault("engine", "deepseek")
    out.setdefault("mode", "thinking" if DEEPSEEK_THINKING else "non-thinking")
    out.setdefault("latency", res.get("timings", {}).get("total_s", 0.0))
    out.setdefault("cache", False)
    out.setdefault("usage", {})
    out.setdefault("prompt_selector", "")
    out.setdefault("prompt_answer", "")
    out.setdefault("justifications",
                   [s.get("justification", "") for s in res.get("selected", [])])
    return out

@app.after_request
def no_cache(resp):
    """Empêche le navigateur de mettre en cache la page (JS toujours à jour)."""
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "fiqh.db")

# Cache du moteur RAG : le chargement du modèle d'embedding (sentence-transformers)
# prend ~30-45 s sur CPU. On ne le fait qu'UNE fois (première question), puis on
# réutilise le même moteur — sinon chaque clic sur "Obtenir la réponse" relançait
# tout le chargement et la page semblait gelée.
#
# Deux corrections apportées :
#  1. THREAD-SAFE : Flask est multi-thread. Sans verrou, deux requêtes simultanées
#     pouvaient voir `_engine_cache is None` et construire CHACUNE un RagEngine
#     (double chargement du SentenceTransformer, ~30-45 s, et double RAM). Le
#     double-checked locking garantit une construction unique.
#  2. CHARGEMENT DIFFÉRÉ : on ne construit plus le moteur dès le premier appel.
#     Si aucun hadith n'est sélectionné, /api/ask et /api/agent renvoient
#     directement l'erreur « Aucun hadith sélectionné » (elles gèrent déjà
#     `embedder is None`) sans faire patienter l'utilisateur 30-45 s pour rien.
_engine_cache = None
_engine_lock = threading.Lock()
def get_engine():
    """Retourne le moteur RAG unique, thread-safe (double-checked locking).

    Le RagEngine n'est construit qu'UNE fois (le SentenceTransformer est lourd :
    ~30-45 s de chargement sur CPU). Le chargement de l'index (embedder) est
    différé au premier besoin, via ensure_loaded() — la signature de sélection
    y est vérifiée sous verrou, ce qui évite les double-rebuilds concurrents.
    """
    global _engine_cache
    if _engine_cache is None:
        with _engine_lock:
            if _engine_cache is None:
                _engine_cache = RagEngine()  # embedder=None : chargé au 1er besoin
    return _engine_cache


def ensure_loaded(engine):
    """Charge/recharge l'index si nécessaire (sélection vide, ou signature changée).

    Protégé par _INDEX_LOCK : une seule construction simultanée de l'index
    (Flask multi-thread, deux requêtes avec des sélections différentes ne
    peuvent plus déclencher un double rebuild / double embedding CPU).
    Retourne le nombre de hadiths indexés (0 si aucun sélectionné).
    """
    from rag_engine import _sel_signature
    con = _db()
    sig = ""
    try:
        sig = _sel_signature(con)
    finally:
        con.close()
    if not sig:
        return 0  # aucune sélection : rien à charger
    if engine.embedder is None or engine.embedder.get("signature") != sig:
        # CORRECTION DEADLOCK : load() gère déjà son propre verrouage interne
        # (_INDEX_LOCK, non réentrant) et re-vérifie la signature sous verrou.
        # Acquérir _INDEX_LOCK ici AVANT d'appeler load() provoquait un deadlock
        # (le thread se bloquait sur lui-même en ré-acquérant le même verrou).
        engine.load()
    return len(engine.embedder.get("hadiths", []))

# ------------------------------------------------------------------ Helpers
def _db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    # Empêche les doublons dans `selected` (les anciennes tables n'avaient pas
    # de contrainte UNIQUE, ce qui faisait gonfler le compteur à chaque clic).
    try:
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_selected_sid ON selected(sid)")
    except sqlite3.IntegrityError:
        # Doublons pré-existants : on les fusionne une seule fois.
        con.execute("""
            DELETE FROM selected WHERE rowid NOT IN (
                SELECT MIN(rowid) FROM selected GROUP BY sid)
        """)
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_selected_sid ON selected(sid)")
    con.commit()
    return con


def hadith_list(category_id=None, search="", page=1, per_page=20):
    con = _db()
    where, params = [], []
    if category_id:
        where.append("category_id = ?"); params.append(category_id)
    if search:
        where.append("(title_fr LIKE ? OR text_fr LIKE ? OR text_ar LIKE ?)")
        like = f"%{search}%"
        params += [like, like, like]
    w = ("WHERE " + " AND ".join(where)) if where else ""
    total = con.execute(f"SELECT COUNT(*) FROM hadiths {w}", params).fetchone()[0]
    rows = con.execute(f"SELECT * FROM hadiths {w} ORDER BY category_fr, sid LIMIT ? OFFSET ?",
                       params + [per_page, (page - 1) * per_page]).fetchall()
    sel = {r["sid"] for r in con.execute("SELECT sid FROM selected")}
    con.close()
    return total, [dict(r) | {"checked": r["sid"] in sel} for r in rows]


# ------------------------------------------------------------------ Pages
@app.route("/")
def index():
    return render_template_string(HTML_INDEX)


@app.route("/api/categories")
def api_categories():
    con = _db()
    rows = con.execute("""
        SELECT c.category_id, c.category_fr,
               COUNT(h.sid) AS total,
               SUM(CASE WHEN s.sid IS NOT NULL THEN 1 ELSE 0 END) AS selected
        FROM (SELECT DISTINCT category_id, category_fr FROM hadiths) c
        LEFT JOIN hadiths h ON h.category_id = c.category_id
        LEFT JOIN selected s ON s.sid = h.sid
        GROUP BY c.category_id ORDER BY c.category_fr
    """).fetchall()
    con.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/hadiths")
def api_hadiths():
    cat = request.args.get("category") or None
    q = request.args.get("q") or ""
    page = int(request.args.get("page", 1))
    total, rows = hadith_list(cat, q, page)
    return jsonify({"total": total, "page": page, "items": rows})


@app.route("/api/select", methods=["POST"])
def api_select():
    data = request.get_json(force=True)
    sid = data.get("sid"); checked = data.get("checked", False)
    category_id = data.get("category_id")
    con = _db()
    if sid:
        if checked:
            con.execute("INSERT OR IGNORE INTO selected (sid) VALUES (?)", (sid,))
        else:
            con.execute("DELETE FROM selected WHERE sid = ?", (sid,))
    elif category_id:
        if checked:
            con.execute("INSERT OR IGNORE INTO selected(sid) SELECT sid FROM hadiths WHERE category_id = ?", (category_id,))
        else:
            con.execute("DELETE FROM selected WHERE sid IN (SELECT sid FROM hadiths WHERE category_id = ?)", (category_id,))
    con.commit(); con.close()
    return jsonify({"ok": True})


@app.route("/api/stats")
def api_stats():
    con = _db()
    total = con.execute("SELECT COUNT(*) FROM hadiths").fetchone()[0]
    sel = con.execute("SELECT COUNT(*) FROM selected").fetchone()[0]
    con.close()
    return jsonify({"total": total, "selected": sel})


@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question vide"}), 400
    engine = get_engine()
    n = ensure_loaded(engine)
    if n == 0:
        return jsonify({"error": "Aucun hadith sélectionné. Cochez des hadiths dans l'onglet Sélection."}), 400
    # k plafonné à 5 (latence) : build_prompt borne déjà le prompt à 5 hadiths,
    # on aligne le rappel pour que `retrieved` = exactement ce que voit le LLM
    results = engine.search(question, k=min(int(data.get("k", 5)), 5))
    prompt = build_prompt(question, results)
    response = None
    if data.get("use_llm", True):
        try:
            response = query_llm(prompt, model=data.get("llm_model", "qwen3:1.7b"))
        except Exception as e:
            response = f"[Erreur LLM : {e}]"
    return jsonify({
        "question": question,
        "selected_indexed": n,
        "retrieved": [{"sid": h["sid"], "score": s, "category": h.get("category_fr", ""),
                       "title": h.get("title_fr", ""), "text_ar": h.get("text_ar", "")[:200],
                       "text_fr": h.get("text_fr", "")[:200], "references": h.get("references_ar", "")}
                      for h, s in results],
        "prompt": prompt,
        "response": response,
    })


@app.route("/api/agent", methods=["POST"])
def api_agent():
    """Pipeline agentique : rappel hybride (~60 candidats) → le LLM sélectionne
    lui-même 3-5 hadiths justifiés → réponse finale sur ces seuls hadiths."""
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question vide"}), 400

    engine = get_engine()
    n = ensure_loaded(engine)
    if n == 0:
        return jsonify({"error": "Aucun hadith sélectionné. Cochez des hadiths dans l'onglet Sélection."}), 400

    result = run_agent(question, engine,
                       model=data.get("llm_model") or None,
                       pool_size=data.get("pool_size") or None)

    return jsonify({
        "question": question,
        "selected_indexed": result.get("selected_indexed", 0),
        "engine": result.get("engine", "deepseek"),
        "mode": result.get("mode", ""),
        "model": result.get("model", ""),
        "retrieved": result.get("retrieved", []),
        "selected": result.get("selected", []),
        "justifications": result.get("justifications", []),
        "response": result.get("response", ""),
        "response_ar": result.get("response_ar", ""),
        "cache": result.get("cache", False),
        "usage": result.get("usage", {}),
        "latency": result.get("latency", 0.0),
        "prompt_selector": result.get("prompt_selector", ""),
        "prompt_answer": result.get("prompt_answer", ""),
        "error": result.get("error"),
        "timings": result.get("timings", {}),
        "status": result.get("status"),
    })


HTML_INDEX = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<title>Agent Fiqh — Hadiths & Jurisprudence</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f4efe6;--card:#fffdf8;--ink:#2b2118;--accent:#0e7c5a;--gold:#c9a227;}
*{box-sizing:border-box}
body{margin:0;font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{background:linear-gradient(135deg,#123c2a,#0e7c5a);color:#fff;padding:18px 24px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px}
header h1{margin:0;font-size:22px}
.badge{background:rgba(255,255,255,.15);padding:4px 12px;border-radius:20px;font-size:13px}
nav{display:flex;gap:8px;padding:12px 24px;background:#fff;border-bottom:1px solid #e5dccb}
nav button{border:none;background:none;padding:8px 16px;font-size:15px;cursor:pointer;border-radius:8px;color:var(--ink);font-weight:600}
nav button.active{background:var(--accent);color:#fff}
main{padding:20px 24px;max-width:1200px;margin:0 auto}
.panel{display:none}
.panel.active{display:block}
.card{background:var(--card);border:1px solid #e5dccb;border-radius:12px;padding:16px;margin-bottom:14px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
input[type=text],select{font-size:15px;padding:8px 12px;border:1px solid #cbbfa8;border-radius:8px;background:#fff}
button.primary{background:var(--accent);color:#fff;border:none;padding:10px 18px;border-radius:8px;font-size:15px;cursor:pointer;font-weight:600}
button.primary:disabled{opacity:.5;cursor:wait}
button.ghost{background:#fff;border:1px solid var(--accent);color:var(--accent);padding:8px 14px;border-radius:8px;cursor:pointer;font-weight:600}
.tag{display:inline-block;background:#f0e8d8;border-radius:6px;padding:2px 8px;font-size:12px;margin:2px}
.hadith{border:1px solid #e5dccb;border-left:4px solid var(--gold);border-radius:8px;padding:12px;margin:8px 0;background:#fff}
.hadith h4{margin:0 0 6px;font-size:15px}
.ar{font-family:'Amiri','Scheherazade New','Traditional Arabic',serif;direction:rtl;font-size:20px;line-height:1.9;color:#1c3a2a}
.fr{font-size:14px;color:#444;margin-top:6px}
.ref{font-size:12px;color:#7a6f5c;margin-top:4px}
.answer{background:#f0faf4;border:1px solid #bfe3d2;border-radius:12px;padding:18px;white-space:pre-wrap;line-height:1.7;font-size:15px}
.loading{opacity:.5;pointer-events:none}
.pagination{display:flex;gap:8px;align-items:center;margin-top:10px}
.cat{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px 10px;border:1px solid #e5dccb;border-radius:8px;margin:6px 0;background:#fff}
.cat .meta{font-size:13px;color:#7a6f5c}
textarea{width:100%;font-size:15px;padding:12px;border:1px solid #cbbfa8;border-radius:8px;min-height:90px;font-family:inherit}
.small{font-size:12px;color:#7a6f5c}
</style></head><body>
<header><h1>☪ Agent Fiqh — Jurisprudence par les hadiths</h1>
<div class="row"><span class="badge" id="statBadge">Chargement…</span></div></header>
<nav>
<button class="active" data-p="select" onclick="show('select')">📚 Sélection des hadiths</button>
<button data-p="ask" onclick="show('ask')">❓ Poser une question</button>
</nav>
<main>
<div id="panel-select" class="panel active">
  <div class="card">
    <div class="row" style="justify-content:space-between">
      <div class="row">
        <input type="text" id="search" placeholder="🔍 Rechercher un hadith (FR/AR)…" style="width:320px" oninput="debounce(loadHadiths,300)()">
        <select id="catFilter" onchange="loadHadiths(1)"><option value="">Toutes les catégories</option></select>
      </div>
      <button class="ghost" onclick="clearSelection()">Décocher tout</button>
    </div>
  </div>
  <div id="catlist" class="card"></div>
  <div id="hlist"></div>
  <div id="pager" class="pagination"></div>
</div>
<div id="panel-ask" class="panel">
  <div class="card">
    <h3 style="margin-top:0">Posez une question de jurisprudence</h3>
    <textarea id="question" placeholder="Ex : Comment faire les ablutions avant la prière ? / ما هي شروط صحة الوضوء؟"></textarea>
    <div class="row" style="margin-top:10px;flex-wrap:wrap;gap:10px">
      <label class="small" style="display:flex;align-items:center;gap:6px">
        <select id="llmChoice" onchange="updateLlmHint()" style="padding:6px 10px;border-radius:8px;border:1px solid #ccc;font-size:14px">
          <option value="deepseek">DeepSeek (API — sélection agentique)</option>
          <option value="qwen">Qwen (Ollama local — RAG classique)</option>
        </select>
      </label>
      <button class="primary" id="askBtn" onclick="ask()">💬 Obtenir la réponse</button>
    </div>
    <div class="small" id="llmHint" style="margin-top:6px;color:#666"></div>
    <div class="small" id="askInfo"></div>
  </div>
  <div id="askResult"></div>
</div>
</main>
<script>
let curPage=1, perPage=20;
function $(id){return document.getElementById(id)}
function show(p){
  document.querySelectorAll('.panel').forEach(x=>x.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(x=>x.classList.remove('active'));
  $('panel-'+p).classList.add('active');
  document.querySelector(`nav button[data-p=${p}]`).classList.add('active');
  if(p==='select'){loadStats();loadCats();loadHadiths(1);}
}
async function j(url,opt){const r=await fetch(url,opt);return r.json()}
async function loadStats(){
  const s=await j('/api/stats');
  $('statBadge').textContent=`📖 ${s.total} hadiths collectés — ☑ ${s.selected} autorisés`;
}
async function loadCats(){
  const cats=await j('/api/categories');
  const sel=$('catFilter');
  const old=sel.value;
  sel.innerHTML='<option value="">Toutes les catégories</option>'+cats.map(c=>`<option value="${c.category_id}">${c.category_fr} (${c.selected}/${c.total})</option>`).join('');
  sel.value=old;
  $('catlist').innerHTML=cats.map(c=>`<div class="cat"><div><strong>${c.category_fr}</strong> <div class="meta">${c.selected}/${c.total} autorisés</div></div>
    <button class="ghost" onclick="toggleCat('${c.category_id}',${c.selected===c.total?'false':'true'})">${c.selected===c.total?'Décocher tout':'Tout cocher'}</button></div>`).join('');
}
let debTimer;
function debounce(fn,ms){return function(){clearTimeout(debTimer);debTimer=setTimeout(fn,ms)}}
async function loadHadiths(page){
  curPage=page||1;
  const q=$('search').value, cat=$('catFilter').value;
  const d=await j(`/api/hadiths?category=${encodeURIComponent(cat)}&q=${encodeURIComponent(q)}&page=${curPage}`);
  $('hlist').innerHTML=d.items.map(h=>`
    <div class="hadith">
      <label style="display:flex;gap:10px;align-items:flex-start;cursor:pointer">
        <input type="checkbox" ${h.checked?'checked':''} onchange="toggle('${h.sid}',this.checked)" style="width:18px;height:18px;margin-top:6px">
        <div style="flex:1">
          <h4>${h.title_fr||'—'} <span class="tag">${h.category_fr}</span> <span class="tag">n°${h.sid}</span></h4>
          <div class="ar">${h.text_ar||''}</div>
          <div class="fr">${(h.text_fr||'').slice(0,400)}…</div>
          <div class="ref">Réf : ${h.references_ar||h.grading_fr||''}</div>
        </div>
      </label>
    </div>`).join('')||'<div class="card">Aucun hadith trouvé.</div>';
  const pages=Math.max(1,Math.ceil(d.total/perPage));
  $('pager').innerHTML=`<button class="ghost" ${curPage<=1?'disabled':''} onclick="loadHadiths(${curPage-1})">←</button>
    <span class="small">Page ${curPage}/${pages} — ${d.total} résultats</span>
    <button class="ghost" ${curPage>=pages?'disabled':''} onclick="loadHadiths(${curPage+1})">→</button>`;
  loadStats();
}
async function toggle(sid,checked){
  await j('/api/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid,checked})});
  loadStats();
}
async function toggleCat(cat,checked){
  await j('/api/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({category_id:cat,checked})});
  loadCats();loadHadiths(curPage);loadStats();
}
async function clearSelection(){
  const cats=await j('/api/categories');
  for(const c of cats){await j('/api/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({category_id:c.category_id,checked:false})});}
  loadCats();loadHadiths(1);loadStats();
}
async function ask(){
  const q=$('question').value.trim();
  if(!q){alert("Écrivez une question d'abord.");return}
  const engine=$('llmChoice').value;
  const btn=$('askBtn');btn.disabled=true;btn.classList.add('loading');
  $('askResult').innerHTML=`<div class="card">${engine==='deepseek'?'Sélection agentique des hadiths (DeepSeek)…':'Recherche RAG + réponse (Qwen local)…'}</div>`;
  let d;
  if(engine==='deepseek'){
    d=await j('/api/agent',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:q})});
  }else{
    d=await j('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:q,use_llm:true,llm_model:'qwen3:1.7b',k:5})});
  }
  btn.disabled=false;btn.classList.remove('loading');
  if(d.error){$('askResult').innerHTML=`<div class="card" style="color:#a33">⚠️ ${esc(d.error)}</div>`;return}
  const engineLabel = engine==='deepseek' ? `DeepSeek (${esc(d.model||'')})` : 'Qwen (Ollama local)';
  const lat = d.latency!=null ? ` — ${d.latency.toFixed(1)} s` : '';
  let html=`<div class="card"><h3 style="margin-top:0">💬 Réponse</h3>
    <div class="small" style="margin-bottom:8px">Moteur : <strong>${engineLabel}</strong>${lat}</div>
    <div class="answer">${esc(d.response||'(aucune réponse)')}</div>
    <div class="small">Basée sur ${(d.retrieved||[]).length} hadiths autorisés (${d.selected_indexed||0} indexés).</div></div>`;
  const used = d.retrieved || d.selected || [];
  if(used.length){
    html+='<div class="card"><h3>📜 Hadiths utilisés</h3>'+used.map(r=>`
      <div class="hadith"><h4>${esc(r.title||r.title_fr||'')} <span class="tag">n°${r.sid}</span> <span class="tag">${r.category||r.category_fr||''}</span>${r.score!=null?` <span class="tag">pertinence ${r.score.toFixed(2)}</span>`:''}</h4>
      <div class="ar">${esc(r.text_ar||'')}</div><div class="fr">${esc(r.text_fr||'')}</div>
      <div class="ref">Réf : ${esc(r.references||r.references_ar||'')}</div>
      ${r.justification?`<div class="small" style="margin-top:4px;color:#0e7c5a">Justification : ${esc(r.justification)}</div>`:''}</div>`).join('')+'</div>';
  }
  if(d.prompt){
    html+=`<details class="card"><summary class="small">Voir le prompt envoyé au LLM</summary><pre class="small" style="white-space:pre-wrap">${esc(d.prompt)}</pre></details>`;
  }
  $('askResult').innerHTML=html;
  $('askInfo').textContent='';
}
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function updateLlmHint(){
  const v=$('llmChoice').value;
  $('llmHint').textContent = v==='deepseek'
    ? 'DeepSeek : le LLM sélectionne lui-même 3-5 hadiths justifiés parmi ~60 candidats, puis rédige la réponse (API, clé dans .env).'
    : 'Qwen (Ollama local) : recherche RAG des 5 hadiths les plus pertinents, puis réponse générée localement.';
}
updateLlmHint();
loadStats();loadCats();loadHadiths(1);
</script></body></html>
"""
