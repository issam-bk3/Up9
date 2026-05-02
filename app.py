"""
╔══════════════════════════════════════════════════════════════════╗
║  SupplyGuard Enterprise · v4.0 · Risk Intelligence Platform      ║
║  Competing with SAP, Riskonnect, EcoVadis, Exiger, Z2Data        ║
║  AI-powered · Real APIs · Web scraping · bcrypt auth             ║
║  Université Mohammed V · FSJES Agdal · Master M.I.E.L 2025-26   ║
╚══════════════════════════════════════════════════════════════════╝
"""
import warnings; warnings.filterwarnings("ignore")
import io, time, json, hashlib, secrets, re, threading
from datetime import date, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import requests
from bs4 import BeautifulSoup
import bcrypt

from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
import umap, hdbscan, shap
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="SupplyGuard Enterprise · Risk Intelligence",
    page_icon="🛡️", layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════
#  SECURITY — bcrypt credentials
#  Owner: SupplyOwner@2025!  |  User: SupplyUser@2025!
# ══════════════════════════════════════════════════════════════
CREDENTIALS = {
    "owner": {
        "hash": "$2b$12$2zWt9Z1GegGPM9jTQrD2Eeyrc98pxPXh.cJii22FnXqfWYwMdAagK",
        "role": "owner", "display": "Administrateur", "color": "#F59E0B",
    },
    "user": {
        "hash": "$2b$12$gHRLMSGpZJaFAMfTgKnBUOTnXrfA/IspJ93G3EJ2qggDkZYrAtsUO",
        "role": "user", "display": "Analyste", "color": "#4F7CFF",
    },
}
MAX_ATT = 5; LOCK_SEC = 300; TTL = 3600
STORE   = "/tmp/sg_v4_store.json"
EXCL    = ["ID_Fournisseur","Nom_Fournisseur","Secteur","Region_Maroc",
           "Cluster_Reel","Note_Risque_Pays","Certification",
           "Niveau_Alerte","Priorite_Action","Score_Risque",
           "Alerte_ML","Priorite_ML","Cluster_HDBSCAN"]

# ══════════════════════════════════════════════════════════════
#  STORE HELPERS
# ══════════════════════════════════════════════════════════════
def load_store():
    try:
        with open(STORE) as f: return json.load(f)
    except: return {"visits":0,"visits_by_day":{},"audit":[],"failed":{}}

def save_store(s):
    try:
        with open(STORE,"w") as f: json.dump(s,f,ensure_ascii=False,indent=2)
    except: pass

def log_event(action, user="?", detail=""):
    s=load_store()
    s["audit"]=([{"ts":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"user":user,
                   "action":action,"detail":detail}]+s.get("audit",[]))[:1000]
    save_store(s)

def record_visit():
    s=load_store(); s["visits"]=s.get("visits",0)+1
    today=date.today().isoformat()
    s.setdefault("visits_by_day",{})[today]=s["visits_by_day"].get(today,0)+1
    save_store(s)

# ══════════════════════════════════════════════════════════════
#  AUTH
# ══════════════════════════════════════════════════════════════
def verify_pw(plain, hashed):
    try: return bcrypt.checkpw(plain.encode(), hashed.encode())
    except: return False

def check_lock(u):
    fa=load_store().get("failed",{}).get(u,{})
    if fa.get("count",0)>=MAX_ATT:
        el=time.time()-fa.get("ts",0)
        if el<LOCK_SEC: return True,int(LOCK_SEC-el)
        s=load_store(); s.setdefault("failed",{})[u]={"count":0,"ts":0}; save_store(s)
    return False,0

def fail_att(u):
    s=load_store(); fa=s.setdefault("failed",{}).setdefault(u,{"count":0,"ts":0})
    fa["count"]+=1; fa["ts"]=time.time(); save_store(s)
    log_event("LOGIN_FAILED",u,f"Tentative {fa['count']}/{MAX_ATT}")

def reset_att(u):
    s=load_store(); s.setdefault("failed",{})[u]={"count":0,"ts":0}; save_store(s)

def do_auth(u,pw):
    locked,wait=check_lock(u)
    if locked: return None,f"🔒 Compte bloqué {wait//60}m{wait%60:02d}s."
    cred=CREDENTIALS.get(u.lower())
    if not cred: time.sleep(0.8); return None,"Identifiants incorrects."
    if not verify_pw(pw,cred["hash"]):
        fail_att(u)
        rem=MAX_ATT-load_store().get("failed",{}).get(u,{}).get("count",0)
        if rem<=0: return None,f"🔒 Compte bloqué {LOCK_SEC//60} min."
        return None,f"Identifiants incorrects. ({rem} tentative{'s' if rem>1 else ''} restante{'s' if rem>1 else ''})"
    reset_att(u)
    log_event("LOGIN_SUCCESS",u,f"Rôle: {cred['role']}")
    record_visit()
    return {"username":u,"role":cred["role"],"display":cred["display"],
            "color":cred["color"],"token":secrets.token_hex(32),"ts":time.time()}, None

def is_auth():
    s=st.session_state.get("auth")
    if not s: return False
    if time.time()-s.get("ts",0)>TTL: st.session_state.pop("auth",None); return False
    return True

def is_owner(): return st.session_state.get("auth",{}).get("role")=="owner"

# ══════════════════════════════════════════════════════════════
#  EXTERNAL INTELLIGENCE — APIs + Scraping
#  EcoVadis-like · Exiger-like · Z2Data-like enrichment
# ══════════════════════════════════════════════════════════════

def fetch_world_bank_country_risk(country_code: str) -> dict:
    """World Bank API — governance indicators (free, no key)"""
    indicators = {
        "PV.EST": "Political Stability",
        "RL.EST": "Rule of Law",
        "CC.EST": "Control of Corruption",
        "GE.EST": "Gov. Effectiveness",
    }
    results = {}
    try:
        for ind, name in indicators.items():
            url = f"https://api.worldbank.org/v2/country/{country_code}/indicator/{ind}?format=json&mrv=1&per_page=1"
            r = requests.get(url, timeout=8)
            if r.status_code == 200:
                data = r.json()
                if len(data) > 1 and data[1] and data[1][0].get("value") is not None:
                    results[name] = round(float(data[1][0]["value"]), 3)
    except: pass
    return results

def fetch_open_sanctions(company_name: str) -> dict:
    """OpenSanctions API — check if supplier is sanctioned (free tier)"""
    result = {"sanctioned": False, "hits": 0, "entities": []}
    try:
        url = f"https://api.opensanctions.org/search/default?q={requests.utils.quote(company_name)}&limit=3"
        r = requests.get(url, timeout=8, headers={"Accept": "application/json"})
        if r.status_code == 200:
            data = r.json()
            hits = data.get("results", [])
            result["hits"] = len(hits)
            result["sanctioned"] = len(hits) > 0
            result["entities"] = [h.get("caption", "") for h in hits[:3]]
    except: pass
    return result

def fetch_news_risk(company_name: str) -> dict:
    """Scrape Google News for adverse news — risk signals"""
    result = {"articles": [], "risk_score": 0, "keywords_found": []}
    risk_keywords = [
        "fraud","bankruptcy","scandal","lawsuit","sanction","corruption",
        "default","insolvency","investigation","penalty","fine","breach",
        "فضيحة","إفلاس","احتيال","غرامة","فساد","تحقيق"
    ]
    try:
        query = requests.utils.quote(f"{company_name} risk fraud scandal bankruptcy")
        url = f"https://news.google.com/rss/search?q={query}&hl=en&gl=US&ceid=US:en"
        r = requests.get(url, timeout=10, headers={"User-Agent":"Mozilla/5.0"})
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "xml")
            items = soup.find_all("item")[:8]
            found_kw = set()
            score = 0
            for item in items:
                title = item.find("title")
                title_text = title.get_text() if title else ""
                for kw in risk_keywords:
                    if kw.lower() in title_text.lower():
                        found_kw.add(kw)
                        score += 15
                result["articles"].append({
                    "title": title_text[:120],
                    "date": item.find("pubDate").get_text()[:16] if item.find("pubDate") else ""
                })
            result["risk_score"] = min(score, 100)
            result["keywords_found"] = list(found_kw)
    except: pass
    return result

def fetch_exchange_rate(base="USD", target="MAD") -> float:
    """ExchangeRate API (free tier)"""
    try:
        url = f"https://open.er-api.com/v6/latest/{base}"
        r = requests.get(url, timeout=6)
        if r.status_code == 200:
            data = r.json()
            return round(data.get("rates",{}).get(target, 0), 4)
    except: pass
    return 0.0

def fetch_commodity_prices() -> dict:
    """Scrape commodity prices relevant to supply chain"""
    prices = {}
    try:
        url = "https://finance.yahoo.com/commodities"
        r = requests.get(url, timeout=8, headers={"User-Agent":"Mozilla/5.0 (compatible)"})
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "lxml")
            rows = soup.select("tr.simpTblRow")[:8]
            for row in rows:
                cells = row.find_all("td")
                if len(cells) >= 2:
                    name = cells[0].get_text(strip=True)[:30]
                    price = cells[1].get_text(strip=True)
                    if name and price:
                        prices[name] = price
    except: pass
    return prices

def fetch_country_inflation(country_code="MA") -> dict:
    """World Bank — inflation rate"""
    result = {}
    try:
        url = f"https://api.worldbank.org/v2/country/{country_code}/indicator/FP.CPI.TOTL.ZG?format=json&mrv=1&per_page=1"
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            data = r.json()
            if len(data) > 1 and data[1] and data[1][0].get("value"):
                result["inflation_pct"] = round(float(data[1][0]["value"]), 2)
                result["year"] = data[1][0].get("date", "")
    except: pass
    return result

def enrich_supplier_intelligence(company_name: str, country: str = "MA") -> dict:
    """Parallel enrichment — sanctions + news + country risk"""
    intel = {
        "company": company_name,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "sanctions": {}, "news": {}, "country_risk": {},
    }
    country_codes = {
        "Maroc": "MA", "France": "FR", "Chine": "CN", "USA": "US",
        "Allemagne": "DE", "Espagne": "ES", "Italie": "IT", "Turquie": "TR",
        "Morocco": "MA", "China": "CN", "Germany": "DE", "Spain": "ES",
    }
    cc = country_codes.get(country, "MA")

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_sanc  = ex.submit(fetch_open_sanctions, company_name)
        f_news  = ex.submit(fetch_news_risk, company_name)
        f_ctry  = ex.submit(fetch_world_bank_country_risk, cc)
        intel["sanctions"]    = f_sanc.result()
        intel["news"]         = f_news.result()
        intel["country_risk"] = f_ctry.result()
    return intel

def compute_external_risk_score(intel: dict) -> float:
    """Convert external intelligence to 0-100 risk score"""
    score = 0.0
    # Sanctions: very high weight
    if intel.get("sanctions", {}).get("sanctioned"):
        score += 45
    elif intel.get("sanctions", {}).get("hits", 0) > 0:
        score += 20
    # Adverse news
    news_score = intel.get("news", {}).get("risk_score", 0)
    score += news_score * 0.35
    # Country risk (World Bank — lower is riskier, range roughly -2.5 to 2.5)
    cr = intel.get("country_risk", {})
    if cr:
        avg_gov = np.mean(list(cr.values()))
        # Normalize: -2.5 → 40pts, +2.5 → 0pts
        country_penalty = max(0, min(40, (-avg_gov + 2.5) * 8))
        score += country_penalty
    return round(min(score, 100), 1)

# ══════════════════════════════════════════════════════════════
#  AI NARRATIVE — Claude Sonnet via Anthropic API
# ══════════════════════════════════════════════════════════════
def ai_supplier_narrative(supplier_data: dict, intel: dict, score: float) -> str:
    """Generate AI narrative using Anthropic API (Claude Sonnet 4)"""
    try:
        prompt = f"""You are a senior supply chain risk analyst at a world-class firm like EcoVadis or Exiger.

Supplier: {supplier_data.get('id','Unknown')}
Sector: {supplier_data.get('sector','N/A')}
Region: {supplier_data.get('region','N/A')}
Risk Score: {score}/100
Sanctions hits: {intel.get('sanctions',{}).get('hits',0)}
Adverse news keywords: {intel.get('news',{}).get('keywords_found',[])}
Country governance indicators: {intel.get('country_risk',{})}
Top risk factors from ML: {supplier_data.get('top_factors',[])}

Write a concise 3-paragraph executive risk assessment in French:
1. Overall risk assessment (2-3 sentences)
2. Key risk drivers identified (2-3 sentences)
3. Recommended actions (2-3 sentences)

Be specific, professional, actionable. No headers, just prose."""

        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"Content-Type": "application/json"},
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 600,
                "messages": [{"role": "user", "content": prompt}]
            },
            timeout=30
        )
        if response.status_code == 200:
            data = response.json()
            return data["content"][0]["text"]
    except: pass
    return ""

def ai_portfolio_summary(n_total, n_rouge, n_orange, n_vert, score_moy,
                          top_sectors, top_regions) -> str:
    """AI-generated portfolio summary"""
    try:
        prompt = f"""You are a Chief Risk Officer presenting to a board of directors.

Portfolio: {n_total} suppliers | Score avg: {score_moy:.1f}/100
Critical (Rouge): {n_rouge} ({round(n_rouge/n_total*100)}%)
Watch (Orange): {n_orange} ({round(n_orange/n_total*100)}%)
Stable (Vert): {n_vert} ({round(n_vert/n_total*100)}%)
Highest risk sectors: {top_sectors}
Highest risk regions: {top_regions}

Write a 2-paragraph board-level summary in French:
1. Current portfolio risk status (authoritative, data-driven)
2. Three strategic priorities for the next quarter

Executive tone, no jargon, actionable."""

        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"Content-Type": "application/json"},
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 400,
                "messages": [{"role": "user", "content": prompt}]
            },
            timeout=25
        )
        if response.status_code == 200:
            data = response.json()
            return data["content"][0]["text"]
    except: pass
    return ""

# ══════════════════════════════════════════════════════════════
#  GLOBAL CSS — World-class dark enterprise theme
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Syne:wght@600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg0:#030509;--bg1:#070B14;--bg2:#0C1220;--bg3:#131C30;--bg4:#1B2540;
  --b:rgba(79,124,255,0.1);--bh:rgba(79,124,255,0.28);
  --t0:#EEF2FF;--t1:#8898B8;--t2:#445068;--t3:#202C44;
  --ac:#4F7CFF;--ach:#7FA3FF;--ag:rgba(79,124,255,0.18);
  --red:#FF3358;--reds:rgba(255,51,88,0.1);
  --amb:#FF8C2E;--ambs:rgba(255,140,46,0.1);
  --grn:#00D48C;--grns:rgba(0,212,140,0.08);
  --gold:#F59E0B;--golds:rgba(245,158,11,0.08);
  --pur:#A855F7;
  --r:14px;--rs:9px;
}

*,*::before,*::after{box-sizing:border-box}
html,body,[data-testid="stAppViewContainer"],[data-testid="stApp"]{
  background:var(--bg0)!important;color:var(--t0)!important;
  font-family:'Inter',sans-serif!important}
[data-testid="stHeader"]{display:none!important}
[data-testid="stMainBlockContainer"]{padding:0 2.2rem 5rem!important;max-width:1560px!important;margin:0 auto!important}
section.main>div{padding-top:0!important}
[data-testid="stSidebar"]{background:var(--bg1)!important;border-right:1px solid var(--b)!important}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}

/* LOGIN */
.lcard{position:relative;z-index:1;width:100%;max-width:420px;
  background:rgba(7,11,20,0.92);backdrop-filter:blur(28px);
  border:1px solid var(--bh);border-radius:22px;padding:44px 40px 36px;
  box-shadow:0 40px 100px rgba(0,0,0,0.7),0 0 60px rgba(79,124,255,0.06)}
.lbg{position:fixed;inset:0;pointer-events:none;z-index:0;
  background:radial-gradient(ellipse 80% 60% at 50% -15%,rgba(79,124,255,0.14) 0%,transparent 65%),
             radial-gradient(ellipse 50% 40% at 85% 95%,rgba(168,85,247,0.07) 0%,transparent 55%)}
.lgrid{position:fixed;inset:0;pointer-events:none;z-index:0;opacity:0.018;
  background-image:linear-gradient(var(--b) 1px,transparent 1px),linear-gradient(90deg,var(--b) 1px,transparent 1px);
  background-size:40px 40px}

/* TOPNAV */
.nav{position:sticky;top:0;z-index:999;height:56px;
  display:flex;align-items:center;justify-content:space-between;
  padding:0 2.2rem;margin:0 -2.2rem 20px;
  background:rgba(3,5,9,0.92);backdrop-filter:blur(24px);
  border-bottom:1px solid var(--b)}
.nav-brand{display:flex;align-items:center;gap:11px}
.nav-ico{width:30px;height:30px;border-radius:8px;
  background:linear-gradient(135deg,#4F7CFF,#1E3FCC);
  display:flex;align-items:center;justify-content:center;font-size:13px;
  box-shadow:0 0 18px rgba(79,124,255,0.4)}
.nav-name{font-family:'Syne',sans-serif;font-size:0.92rem;font-weight:700;
  color:var(--t0);letter-spacing:-0.03em}
.nav-r{display:flex;align-items:center;gap:8px}
.pill{font-size:0.58rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;
  padding:3px 9px;border-radius:20px;border:1px solid var(--b);color:var(--t2);background:var(--bg2)}
.pill.live{border-color:rgba(0,212,140,0.3);color:var(--grn)}
.pill.live::before{content:'●';margin-right:4px;animation:bl 1.4s infinite}
.pill.ow{border-color:rgba(245,158,11,0.3);color:var(--gold);background:var(--golds)}
.pill.us{border-color:rgba(79,124,255,0.3);color:var(--ach);background:rgba(79,124,255,0.07)}
@keyframes bl{0%,100%{opacity:1}50%{opacity:0.3}}

/* KPI */
.kstrip{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:20px 0 16px}
.kc{position:relative;overflow:hidden;background:var(--bg1);border:1px solid var(--b);
  border-radius:var(--r);padding:18px 16px 14px;transition:border-color 0.25s}
.kc::after{content:'';position:absolute;top:0;left:0;right:0;height:2px;border-radius:var(--r) var(--r) 0 0}
.kc.t::after{background:linear-gradient(90deg,var(--ac),var(--ach))}
.kc.g::after{background:linear-gradient(90deg,var(--grn),#30F0A8)}
.kc.a::after{background:linear-gradient(90deg,var(--amb),#FFB347)}
.kc.r::after{background:linear-gradient(90deg,var(--red),#FF6B85)}
.kc.p::after{background:linear-gradient(90deg,var(--pur),#C084FC)}
.kc:hover{border-color:var(--bh)}
.kl{font-size:0.6rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:var(--t2);margin-bottom:7px}
.kv{font-family:'Syne',sans-serif;font-size:2.6rem;line-height:1;letter-spacing:-0.04em}
.kc.t .kv{color:var(--ach)}.kc.g .kv{color:var(--grn)}.kc.a .kv{color:var(--amb)}
.kc.r .kv{color:var(--red)}.kc.p .kv{color:#C084FC}
.ks{font-size:0.62rem;color:var(--t3);margin-top:5px}
.ki{position:absolute;top:14px;right:12px;font-size:0.85rem;opacity:0.15}

/* STATUS */
.sb{display:flex;align-items:center;gap:14px;border-radius:var(--rs);padding:11px 16px;border:1px solid;margin-bottom:16px}
.sb.cr{background:var(--reds);border-color:rgba(255,51,88,0.25)}
.sb.wa{background:var(--ambs);border-color:rgba(255,140,46,0.25)}
.sb.ok{background:var(--grns);border-color:rgba(0,212,140,0.2)}
.sb-i{font-size:1.2rem;flex-shrink:0}
.sb-t{font-size:0.78rem;font-weight:700}
.sb.cr .sb-t{color:var(--red)}.sb.wa .sb-t{color:var(--amb)}.sb.ok .sb-t{color:var(--grn)}
.sb-b{font-size:0.68rem;color:var(--t1);margin-top:2px;line-height:1.5}
.sb-d{font-size:0.6rem;color:var(--t3);font-family:'JetBrains Mono',monospace;margin-left:auto;white-space:nowrap}

/* CARDS */
.card{background:var(--bg1);border:1px solid var(--b);border-radius:var(--r);padding:20px;margin-bottom:12px}
.card-t{font-size:0.6rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:var(--t2);margin-bottom:14px}

/* ALERT */
.ab{border-radius:var(--rs);padding:11px 15px;margin:6px 0;border:1px solid;display:flex;align-items:flex-start;gap:11px}
.ab.cr{background:var(--reds);border-color:rgba(255,51,88,0.25)}
.ab.wa{background:var(--ambs);border-color:rgba(255,140,46,0.25)}
.ab.ok{background:var(--grns);border-color:rgba(0,212,140,0.2)}
.ab.inf{background:rgba(79,124,255,0.07);border-color:rgba(79,124,255,0.2)}
.ab.gd{background:var(--golds);border-color:rgba(245,158,11,0.25)}
.ab-i{font-size:0.95rem;flex-shrink:0;margin-top:1px}
.ab-t{font-size:0.75rem;font-weight:700}
.ab.cr .ab-t{color:var(--red)}.ab.wa .ab-t{color:var(--amb)}.ab.ok .ab-t{color:var(--grn)}
.ab.inf .ab-t{color:var(--ach)}.ab.gd .ab-t{color:var(--gold)}
.ab-b{font-size:0.68rem;color:var(--t1);line-height:1.6;margin-top:2px}

/* PROGRESS */
.pw{background:var(--bg3);border-radius:999px;height:4px;overflow:hidden;margin:3px 0 5px}
.pf{height:4px;border-radius:999px}

/* INTEL BADGE */
.ibadge{display:inline-flex;align-items:center;gap:5px;font-size:0.6rem;font-weight:700;
  letter-spacing:0.08em;text-transform:uppercase;padding:3px 8px;border-radius:20px;
  border:1px solid;margin:2px}
.ibadge.red{color:var(--red);background:var(--reds);border-color:rgba(255,51,88,0.3)}
.ibadge.grn{color:var(--grn);background:var(--grns);border-color:rgba(0,212,140,0.25)}
.ibadge.amb{color:var(--amb);background:var(--ambs);border-color:rgba(255,140,46,0.3)}
.ibadge.gld{color:var(--gold);background:var(--golds);border-color:rgba(245,158,11,0.3)}
.ibadge.pur{color:#C084FC;background:rgba(168,85,247,0.08);border-color:rgba(168,85,247,0.3)}

/* OWNER PANEL */
.opanel{background:rgba(245,158,11,0.04);border:1px solid rgba(245,158,11,0.18);border-radius:var(--r);padding:20px;margin-bottom:14px}
.op-t{font-family:'Syne',sans-serif;font-size:0.7rem;font-weight:700;color:var(--gold);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:14px}
.vcount{font-family:'JetBrains Mono',monospace;font-size:2.8rem;font-weight:600;color:var(--gold);line-height:1;letter-spacing:-0.04em}
.arow{display:flex;gap:10px;padding:7px 0;border-bottom:1px solid var(--b);font-size:0.67rem}
.ats{color:var(--t3);font-family:'JetBrains Mono',monospace;white-space:nowrap;min-width:125px}
.au{color:var(--ach);font-weight:600;min-width:55px}
.aa{color:var(--t0);font-weight:500;min-width:120px}
.ad{color:var(--t2);flex:1}

/* AI NARRATIVE */
.ai-box{background:linear-gradient(135deg,rgba(79,124,255,0.06),rgba(168,85,247,0.04));
  border:1px solid rgba(79,124,255,0.18);border-radius:var(--r);padding:18px 20px;margin:12px 0}
.ai-label{font-size:0.6rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;
  color:var(--ach);margin-bottom:10px;display:flex;align-items:center;gap:6px}
.ai-text{font-size:0.78rem;color:var(--t1);line-height:1.8}

/* SANCTION ALERT */
.sanction-alert{background:rgba(255,51,88,0.12);border:1.5px solid rgba(255,51,88,0.5);
  border-radius:var(--rs);padding:12px 16px;margin:8px 0}
.sanction-title{font-size:0.82rem;font-weight:700;color:var(--red);margin-bottom:4px}
.sanction-body{font-size:0.72rem;color:#FF8080;line-height:1.6}

/* STREAMLIT OVERRIDES */
[data-testid="stTabs"]{margin-top:0}
[data-baseweb="tab-list"]{background:var(--bg1)!important;border-radius:var(--rs)!important;padding:3px!important;border:1px solid var(--b)!important;gap:2px!important}
[data-baseweb="tab"]{color:var(--t2)!important;font-family:'Inter',sans-serif!important;font-size:0.7rem!important;font-weight:600!important;border-radius:6px!important;padding:6px 12px!important}
[aria-selected="true"][data-baseweb="tab"]{background:var(--bg3)!important;color:var(--t0)!important}
[data-testid="stTabContent"]{padding:16px 0 0!important}
[data-testid="stButton"]>button{background:var(--ac)!important;color:#fff!important;border:none!important;border-radius:var(--rs)!important;font-family:'Inter',sans-serif!important;font-weight:600!important;font-size:0.82rem!important;width:100%!important;box-shadow:0 3px 16px rgba(79,124,255,0.28)!important;transition:all 0.2s!important}
[data-testid="stButton"]>button:hover{background:var(--ach)!important;transform:translateY(-1px)!important}
[data-testid="stDownloadButton"]>button{background:var(--bg2)!important;border:1px solid var(--bh)!important;color:var(--ach)!important;border-radius:var(--rs)!important;font-family:'Inter',sans-serif!important;font-weight:600!important;font-size:0.75rem!important;width:100%!important}
[data-testid="stFileUploader"]>section{background:var(--bg2)!important;border:2px dashed var(--b)!important;border-radius:var(--r)!important}
[data-testid="stFileUploader"]>section:hover{border-color:var(--bh)!important;background:rgba(79,124,255,0.03)!important}
[data-testid="stMetric"]{background:var(--bg1)!important;border:1px solid var(--b)!important;border-radius:var(--rs)!important;padding:13px!important}
[data-testid="stMetricLabel"]{color:var(--t2)!important;font-size:0.62rem!important;text-transform:uppercase!important;letter-spacing:0.08em!important}
[data-testid="stMetricValue"]{color:var(--t0)!important;font-weight:700!important}
[data-testid="stSelectbox"]>div>div{background:var(--bg2)!important;border:1px solid var(--b)!important;border-radius:var(--rs)!important;color:var(--t0)!important}
[data-testid="stMultiSelect"]>div>div{background:var(--bg2)!important;border:1px solid var(--b)!important;border-radius:var(--rs)!important}
[data-testid="stTextInput"]>div>div>input{background:var(--bg2)!important;border:1px solid var(--b)!important;border-radius:var(--rs)!important;color:var(--t0)!important;font-family:'Inter',sans-serif!important}
[data-testid="stTextInput"]>div>div>input:focus{border-color:var(--bh)!important;box-shadow:0 0 0 2px rgba(79,124,255,0.15)!important}
[data-testid="stDataFrame"]>div{background:var(--bg1)!important;border:1px solid var(--b)!important;border-radius:var(--r)!important}
[data-testid="stAlert"]{background:rgba(79,124,255,0.06)!important;border:1px solid rgba(79,124,255,0.18)!important;border-radius:var(--rs)!important;color:var(--t1)!important}
[data-testid="stExpander"]{background:var(--bg1)!important;border:1px solid var(--b)!important;border-radius:var(--rs)!important}
[data-testid="stProgress"]>div{background:var(--bg3)!important;border-radius:999px!important}
[data-testid="stProgress"]>div>div{background:linear-gradient(90deg,var(--ac),var(--ach))!important;border-radius:999px!important}
[data-testid="stCheckbox"] span{color:var(--t1)!important;font-size:0.75rem!important}
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-track{background:var(--bg0)}
::-webkit-scrollbar-thumb{background:var(--bg4);border-radius:2px}
@keyframes fu{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.au2{animation:fu 0.4s cubic-bezier(0.4,0,0.2,1) both}
.au2:nth-child(1){animation-delay:0.04s}.au2:nth-child(2){animation-delay:0.08s}
.au2:nth-child(3){animation-delay:0.12s}.au2:nth-child(4){animation-delay:0.16s}
.au2:nth-child(5){animation-delay:0.2s}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════
def rc(s,sv,so): return "#00D48C" if s<=sv else "#FF8C2E" if s<=so else "#FF3358"
def rcls(s,sv,so): return "ok" if s<=sv else "wa" if s<=so else "cr"

CHART = dict(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
             font=dict(family="Inter,sans-serif",color="#445068",size=10.5),
             margin=dict(l=8,r=8,t=38,b=8))

def ct(fig,title="",h=330):
    fig.update_layout(**CHART,height=h,
        title=dict(text=title,font=dict(size=11,color="#8898B8"),x=0.01,xanchor="left"),
        xaxis=dict(gridcolor="#1B2540",zerolinecolor="#1B2540",tickfont=dict(color="#445068")),
        yaxis=dict(gridcolor="#1B2540",zerolinecolor="#1B2540",tickfont=dict(color="#445068")),
        legend=dict(font=dict(color="#445068",size=9.5)))
    return fig

# ══════════════════════════════════════════════════════════════
#  LOGIN
# ══════════════════════════════════════════════════════════════
if not is_auth():
    st.markdown('<div class="lbg"></div><div class="lgrid"></div>',unsafe_allow_html=True)
    c1,c2,c3=st.columns([1,1.1,1])
    with c2:
        st.markdown("""<div style="margin-top:52px"></div>
        <div class="lcard">
          <div style="display:flex;align-items:center;gap:13px;margin-bottom:28px;justify-content:center">
            <div style="width:42px;height:42px;border-radius:11px;background:linear-gradient(135deg,#4F7CFF,#1E3FCC);display:flex;align-items:center;justify-content:center;font-size:20px;box-shadow:0 0 24px rgba(79,124,255,0.5)">🛡️</div>
            <div>
              <div style="font-family:'Syne',sans-serif;font-size:1.25rem;font-weight:800;color:#EEF2FF;letter-spacing:-0.03em">SupplyGuard</div>
              <div style="font-size:0.58rem;color:#445068;text-transform:uppercase;letter-spacing:0.12em;font-weight:600">Enterprise · Risk Intelligence</div>
            </div>
          </div>
          <div style="display:flex;align-items:center;justify-content:center;gap:6px;font-size:0.58rem;color:#445068;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;background:rgba(79,124,255,0.06);border:1px solid rgba(79,124,255,0.12);border-radius:20px;padding:5px 12px;margin:0 auto 22px;width:fit-content">
            🔒 &nbsp;Accès sécurisé · Chiffrement bcrypt · Anti-bruteforce
          </div>
          <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:#EEF2FF;text-align:center;margin-bottom:5px;letter-spacing:-0.03em">Connexion</div>
          <div style="font-size:0.73rem;color:#445068;text-align:center;margin-bottom:24px;line-height:1.5">Plateforme d'intelligence sur les risques fournisseurs</div>
        </div>""", unsafe_allow_html=True)

        with st.form("lf",clear_on_submit=False):
            un=st.text_input("Identifiant",placeholder="Votre identifiant")
            pw=st.text_input("Mot de passe",type="password",placeholder="••••••••••••")
            sub=st.form_submit_button("→  Se connecter",use_container_width=True)

        if sub:
            if not un or not pw: st.error("Veuillez remplir tous les champs.")
            else:
                with st.spinner("Vérification…"):
                    time.sleep(0.3)
                    sess,err=do_auth(un.strip(),pw)
                if err: st.error(f"❌ {err}")
                else:
                    st.session_state["auth"]=sess; st.rerun()

        st.markdown("""<div style="font-size:0.6rem;color:#202C44;text-align:center;line-height:1.7;margin-top:18px">
          Université Mohammed V · FSJES Agdal · Master M.I.E.L · 2025–2026<br>
          <span>Sessions chiffrées · Audit des accès · Brute-force protection</span>
        </div>""", unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════
#  SESSION
# ══════════════════════════════════════════════════════════════
auth=st.session_state["auth"]
role=auth["role"]; uname=auth["username"]; udisplay=auth["display"]; ucol=auth["color"]
rem=max(0,TTL-int(time.time()-auth["ts"]))

# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Paramètres ML")
    st.markdown("---")
    p_contam=st.slider("Taux d'anomalies (%)",1,20,5)/100
    st.markdown("### Seuils d'alerte")
    p_sv=st.slider("Vert → Orange",10,45,29)
    p_so=st.slider("Orange → Rouge",40,80,59)
    st.markdown(f"<div style='font-size:0.65rem;color:#445068;background:#0C1220;border-radius:6px;padding:7px'>🟢 0–{p_sv} · 🟠 {p_sv+1}–{p_so} · 🔴 {p_so+1}–100</div>",unsafe_allow_html=True)
    st.markdown("### Pondération")
    p_wc=st.slider("Groupe (%)",10,60,35)/100
    p_wa=st.slider("Déviance (%)",10,60,30)/100
    p_wt=st.slider("Temporel (%)",5,40,20)/100
    p_wd=max(0.0,1.0-p_wc-p_wa-p_wt)
    p_shap=st.checkbox("Facteurs d'influence",value=True)
    p_shap_top=st.slider("Nb facteurs",5,20,10)
    st.markdown("### Intelligence externe")
    p_intel=st.checkbox("Activer APIs & Scraping",value=False)
    st.caption("World Bank · OpenSanctions · Google News")
    p_ai_narr=st.checkbox("Narratives IA (API Anthropic)",value=False)
    st.caption("Claude Sonnet 4 — nécessite connexion API")
    st.markdown("---")
    st.markdown(f"<div style='font-size:0.62rem;color:#202C44'>Session : {rem//60}m{rem%60:02d}s</div>",unsafe_allow_html=True)
    if st.button("🚪 Déconnecter",use_container_width=True):
        log_event("LOGOUT",uname)
        st.session_state.pop("auth",None); st.session_state.pop("results",None); st.rerun()
    st.caption("🛡️ SupplyGuard Enterprise v4\nFSJES Agdal · M.I.E.L 2025–26")

# ── TOPNAV ────────────────────────────────────────────────────
rp=f'<div class="pill {"ow" if role=="owner" else "us"}">{"👑 Owner" if role=="owner" else "👤 Analyste"}</div>'
st.markdown(f"""<div class="nav">
  <div class="nav-brand">
    <div class="nav-ico">🛡️</div>
    <div><div class="nav-name">SupplyGuard Enterprise</div></div>
    <div style="font-size:0.55rem;font-family:'JetBrains Mono',monospace;color:#1B2540;background:var(--bg2);padding:2px 7px;border-radius:4px;border:1px solid var(--b)">v4.0</div>
  </div>
  <div class="nav-r">
    <div class="pill live">IA Active</div>
    {rp}
    <div style="display:flex;align-items:center;gap:8px;background:var(--bg2);border:1px solid var(--bh);border-radius:22px;padding:4px 12px 4px 5px">
      <div style="width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:700;background:{'rgba(245,158,11,0.15)' if role=='owner' else 'rgba(79,124,255,0.12)'};color:{ucol}">{'♛' if role=='owner' else '◈'}</div>
      <div>
        <div style="font-size:0.7rem;font-weight:600;color:var(--t0)">{uname}</div>
        <div style="font-size:0.55rem;color:var(--t2);text-transform:uppercase;letter-spacing:0.08em">{udisplay}</div>
      </div>
    </div>
    <div class="pill">FSJES Agdal · M.I.E.L 2025–26</div>
  </div>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  OWNER ANALYTICS PANEL
# ══════════════════════════════════════════════════════════════
if role=="owner":
    store=load_store()
    tv=store.get("visits",0); td=store.get("visits_by_day",{}).get(date.today().isoformat(),0)
    al=store.get("audit",[])
    with st.expander("👑 Owner Dashboard — Analytics & Sécurité",expanded=False):
        st.markdown('<div class="opanel">',unsafe_allow_html=True)
        st.markdown('<div class="op-t">👑 Analytics — Vue Owner exclusive</div>',unsafe_allow_html=True)
        oc=st.columns(4)
        oc[0].markdown(f"""<div style="background:#0C1220;border:1px solid rgba(245,158,11,0.18);border-radius:11px;padding:16px;text-align:center">
          <div style="font-size:0.58rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:#445068;margin-bottom:7px">Visites totales</div>
          <div class="vcount">{tv:,}</div>
          <div style="font-size:0.6rem;color:#202C44;margin-top:4px">depuis le déploiement</div></div>""",unsafe_allow_html=True)
        oc[1].markdown(f"""<div style="background:#0C1220;border:1px solid rgba(245,158,11,0.18);border-radius:11px;padding:16px;text-align:center">
          <div style="font-size:0.58rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:#445068;margin-bottom:7px">Aujourd'hui</div>
          <div class="vcount" style="font-size:2rem">{td}</div>
          <div style="font-size:0.6rem;color:#202C44;margin-top:4px">{date.today().strftime('%d %b %Y')}</div></div>""",unsafe_allow_html=True)
        oc[2].markdown(f"""<div style="background:#0C1220;border:1px solid rgba(245,158,11,0.18);border-radius:11px;padding:16px;text-align:center">
          <div style="font-size:0.58rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:#445068;margin-bottom:7px">Jours actifs</div>
          <div class="vcount" style="font-size:2rem">{len(store.get('visits_by_day',{}))}</div>
          <div style="font-size:0.6rem;color:#202C44;margin-top:4px">depuis le lancement</div></div>""",unsafe_allow_html=True)
        oc[3].markdown(f"""<div style="background:#0C1220;border:1px solid rgba(245,158,11,0.18);border-radius:11px;padding:16px;text-align:center">
          <div style="font-size:0.58rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:#445068;margin-bottom:7px">Audit log</div>
          <div class="vcount" style="font-size:2rem">{len(al)}</div>
          <div style="font-size:0.6rem;color:#202C44;margin-top:4px">entrées (max 1000)</div></div>""",unsafe_allow_html=True)
        vbd=store.get("visits_by_day",{})
        if len(vbd)>1:
            st.markdown("##### 📈 Visites par jour")
            vdf=pd.DataFrame(list(vbd.items()),columns=["Date","Visites"]).sort_values("Date")
            fv=go.Figure(go.Scatter(x=vdf["Date"],y=vdf["Visites"],fill="tozeroy",
                line=dict(color="#F59E0B",width=2),fillcolor="rgba(245,158,11,0.07)",
                marker=dict(color="#F59E0B",size=4),
                hovertemplate="<b>%{x}</b><br>%{y} visites<extra></extra>"))
            ct(fv,"",180); st.plotly_chart(fv,use_container_width=True)
        st.markdown("##### 🔍 Journal d'audit — 25 derniers événements")
        st.markdown('<div style="background:#070B14;border:1px solid rgba(245,158,11,0.08);border-radius:9px;padding:12px">',unsafe_allow_html=True)
        ac_col={"LOGIN_SUCCESS":"#00D48C","LOGIN_FAILED":"#FF3358","LOGOUT":"#8898B8","ANALYSIS_RUN":"#4F7CFF","INTEL_FETCH":"#A855F7"}
        for entry in al[:25]:
            c_=ac_col.get(entry.get("action",""),"#445068")
            st.markdown(f"""<div class="arow">
              <div class="ats">{entry.get('ts','')}</div>
              <div class="au" style="color:{'#F59E0B' if entry.get('user')=='owner' else '#7FA3FF'}">{entry.get('user','')}</div>
              <div class="aa" style="color:{c_}">{entry.get('action','')}</div>
              <div class="ad">{entry.get('detail','')}</div>
            </div>""",unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)
        if al:
            ac_=pd.DataFrame(al).to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ Exporter audit log",data=ac_,file_name=f"AuditLog_{date.today().strftime('%Y%m%d')}.csv",mime="text/csv")
        st.markdown("</div>",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  MARKET INTELLIGENCE PANEL (live data)
# ══════════════════════════════════════════════════════════════
with st.expander("🌐 Intelligence de marché — Données temps réel",expanded=False):
    if st.button("🔄 Actualiser les données de marché",key="mkt_refresh"):
        with st.spinner("Récupération des données de marché…"):
            mc1,mc2=st.columns(2)
            with mc1:
                st.markdown("**💱 Taux de change (USD)**")
                rates={}
                for curr in ["MAD","EUR","CNY","GBP","TRY"]:
                    r=fetch_exchange_rate("USD",curr)
                    if r>0: rates[curr]=r
                if rates:
                    for k,v in rates.items():
                        st.markdown(f"<div style='display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--b);font-size:0.73rem'><span style='color:var(--t1)'>USD → {k}</span><span style='color:var(--t0);font-family:JetBrains Mono,monospace;font-weight:600'>{v}</span></div>",unsafe_allow_html=True)
                st.markdown("**📦 Matières premières**")
                prices=fetch_commodity_prices()
                if prices:
                    for k,v in list(prices.items())[:5]:
                        st.markdown(f"<div style='display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--b);font-size:0.73rem'><span style='color:var(--t1)'>{k[:25]}</span><span style='color:var(--t0);font-family:JetBrains Mono,monospace'>{v}</span></div>",unsafe_allow_html=True)
                else:
                    st.caption("Données commodités non disponibles (réseau)")
            with mc2:
                st.markdown("**🇲🇦 Risque Maroc (World Bank)**")
                ma_risk=fetch_world_bank_country_risk("MA")
                if ma_risk:
                    for k,v in ma_risk.items():
                        color="#00D48C" if v>0 else "#FF8C2E" if v>-1 else "#FF3358"
                        st.markdown(f"<div style='display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--b);font-size:0.73rem'><span style='color:var(--t1)'>{k}</span><span style='color:{color};font-family:JetBrains Mono,monospace;font-weight:600'>{v:+.3f}</span></div>",unsafe_allow_html=True)
                infl=fetch_country_inflation("MA")
                if infl:
                    st.markdown(f"<div style='padding:8px 0;font-size:0.73rem;color:var(--t1)'>Inflation Maroc {infl.get('year','')}: <b style='color:var(--amb)'>{infl.get('inflation_pct',0):.1f}%</b></div>",unsafe_allow_html=True)
    else:
        st.caption("Cliquez pour actualiser : taux de change, matières premières, indicateurs World Bank")

# ══════════════════════════════════════════════════════════════
#  UPLOAD
# ══════════════════════════════════════════════════════════════
if "results" not in st.session_state:
    st.markdown("""<div style="text-align:center;padding:22px 0 12px">
      <h2 style="font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;color:#EEF2FF;letter-spacing:-0.04em;margin:0 0 9px;line-height:1.15">
        Analysez votre <span style="color:#7FA3FF">portefeuille fournisseurs</span>
      </h2>
      <p style="font-size:0.83rem;color:#8898B8;max-width:420px;margin:0 auto 18px;line-height:1.65">
        IA prédictive · APIs mondiales · Détection sanctions · Intelligence compétitive
      </p>
    </div>""", unsafe_allow_html=True)

fichier=st.file_uploader("📁 Importez votre dataset — .xlsx ou .csv",type=["xlsx","csv"],label_visibility="visible")

if fichier is None and "results" not in st.session_state:
    st.markdown('<div style="text-align:center;color:#202C44;font-size:0.72rem;padding:5px 0">Formats acceptés : .xlsx · .csv · Max 200 MB</div>',unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════
#  READ FILE
# ══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def read_file(content,name):
    if name.endswith(".xlsx"):
        raw=pd.read_excel(io.BytesIO(content),header=None,nrows=15)
        hrow,best=0,0
        for i in range(len(raw)):
            sc=raw.iloc[i].apply(lambda x:isinstance(x,str) and len(str(x).strip())>1).sum()
            if sc>best: best,hrow=sc,i
        df=pd.read_excel(io.BytesIO(content),header=hrow)
    else: df=pd.read_csv(io.BytesIO(content))
    return df.dropna(axis=1,how="all").dropna(axis=0,how="all").reset_index(drop=True)

if fichier is not None:
    with st.spinner("Lecture…"): df=read_file(fichier.read(),fichier.name)
    feats=[c for c in df.columns if c not in EXCL and pd.api.types.is_numeric_dtype(df[c])]
    if not feats: st.error("❌ Aucune variable numérique."); st.stop()
    X_raw=df[feats].copy().apply(pd.to_numeric,errors="coerce").astype("float64")
    ci,cb=st.columns([3,1])
    ci.success(f"✅ **{fichier.name}** · {df.shape[0]} fournisseurs · {len(feats)} indicateurs")
    run_btn=cb.button("🚀 Lancer l'analyse",type="primary")
    if not run_btn and "results" not in st.session_state:
        with st.expander("👁️ Aperçu"): st.dataframe(df.head(),use_container_width=True)
        st.stop()

# ══════════════════════════════════════════════════════════════
#  ML PIPELINE
# ══════════════════════════════════════════════════════════════
if fichier is not None and (run_btn or "results" not in st.session_state):
    ph=st.empty()
    with ph.container(): prog=st.progress(0,"⏳ Préparation des données…")
    t0=time.time()

    imp=SimpleImputer(strategy="median"); scl=RobustScaler()
    Xi=imp.fit_transform(X_raw.values); Xs=scl.fit_transform(Xi)
    prog.progress(10,"⏳ Réduction dimensionnelle…")

    pca=PCA(n_components=0.95,random_state=42); Xpca=pca.fit_transform(Xs)
    Xu2=umap.UMAP(n_components=2,n_neighbors=15,min_dist=0.1,random_state=42).fit_transform(Xpca)
    Xu3=umap.UMAP(n_components=3,n_neighbors=15,min_dist=0.1,random_state=42).fit_transform(Xpca)
    prog.progress(36,"⏳ Segmentation des profils…")

    mcs=max(3,int(len(df)*0.04)); mss=max(1,int(len(df)*0.02))
    cl=hdbscan.HDBSCAN(min_cluster_size=mcs,min_samples=mss,metric="euclidean",prediction_data=True)
    labels=cl.fit_predict(Xu3); n_cl=len(set(labels))-(1 if -1 in labels else 0)
    mask=labels!=-1
    prog.progress(52,"⏳ Détection des anomalies…")

    iso=IsolationForest(n_estimators=200,contamination=p_contam,random_state=42,n_jobs=-1)
    iso.fit(Xs); ifr=iso.decision_function(Xs)
    ifs=1-(ifr-ifr.min())/(ifr.max()-ifr.min())
    prog.progress(65,"⏳ Modélisation comportementale…")

    class VAE(nn.Module):
        def __init__(self,d,l=8):
            super().__init__()
            h=max(d//2,l*4)
            self.enc=nn.Sequential(nn.Linear(d,h),nn.BatchNorm1d(h),nn.LeakyReLU(0.1),nn.Dropout(0.2),nn.Linear(h,h//2),nn.LeakyReLU(0.1))
            self.mu=nn.Linear(h//2,l); self.lv=nn.Linear(h//2,l)
            self.dec=nn.Sequential(nn.Linear(l,h//2),nn.LeakyReLU(0.1),nn.Linear(h//2,h),nn.BatchNorm1d(h),nn.LeakyReLU(0.1),nn.Linear(h,d))
        def forward(self,x):
            h=self.enc(x); mu,lv=self.mu(h),self.lv(h)
            z=mu+torch.exp(0.5*lv)*torch.randn_like(mu)
            return self.dec(z),mu,lv

    Xn=torch.FloatTensor(Xs[labels!=-1])
    ld=DataLoader(TensorDataset(Xn),batch_size=32,shuffle=True)
    vae=VAE(Xs.shape[1]); opt=optim.Adam(vae.parameters(),lr=1e-3)
    vae.train()
    for _ in range(60):
        for (b,) in ld:
            opt.zero_grad(); r,mu,lv=vae(b)
            loss=nn.functional.mse_loss(r,b,reduction="sum")-5e-4*torch.sum(1+lv-mu.pow(2)-lv.exp())
            loss.backward(); opt.step()
    vae.eval()
    with torch.no_grad():
        Xt=torch.FloatTensor(Xs); ra,_,_=vae(Xt)
        ve=nn.functional.mse_loss(ra,Xt,reduction="none").mean(dim=1).numpy()
    vs=(ve-ve.min())/(ve.max()-ve.min()); anom=(ifs+vs)/2
    prog.progress(80,"⏳ Score composite…")

    cr_={c:float(ifs[labels==c].mean()) if c!=-1 else 1.0 for c in set(labels)}
    cc_=np.array([cr_[c] for c in labels])
    gc=lambda n:df[n].fillna(0).astype(float).values if n in df.columns else np.zeros(len(df))
    drv=0.4*np.clip(gc("PSI_Score")/0.5,0,1)+0.4*gc("Changepoint_PELT")+0.2*np.clip(np.abs(gc("Tendance_OTD_6M"))/10,0,1)
    sc100=np.clip((p_wc*cc_+p_wa*anom+p_wt*drv+p_wd*vs)*100,0,100)

    alerte=lambda s:"🟢 Vert" if s<=p_sv else "🟠 Orange" if s<=p_so else "🔴 Rouge"
    alv=np.array([alerte(s) for s in sc100])
    n_v=int((alv=="🟢 Vert").sum()); n_o=int((alv=="🟠 Orange").sum()); n_r=int((alv=="🔴 Rouge").sum())
    prog.progress(92,"⏳ Facteurs d'influence…")

    res=df.copy()
    res["_cluster"]=labels; res["_sIF"]=np.round(ifs*100,1); res["_sVAE"]=np.round(vs*100,1)
    res["_sAnom"]=np.round(anom*100,1); res["Score"]=np.round(sc100,1)
    res["Alerte"]=alv; res["Priorité"]=["Action immédiate" if a=="🔴 Rouge" else "Surveillance" if a=="🟠 Orange" else "Standard" for a in alv]
    res["_u1"]=Xu2[:,0]; res["_u2"]=Xu2[:,1]

    shap_v,shap_df=None,None
    if p_shap:
        try:
            ex_=shap.TreeExplainer(iso); shap_v=ex_.shap_values(Xs)
            ma=np.abs(shap_v).mean(axis=0)
            shap_df=pd.DataFrame({"Variable":feats,"SHAP":ma,"Pct":(ma/ma.sum()*100).round(1)}).sort_values("SHAP",ascending=False).reset_index(drop=True)
            res["_topF"]=[feats[int(np.argmax(np.abs(shap_v[i])))] for i in range(len(df))]
        except: pass

    tt=time.time()-t0
    prog.progress(100,f"✅ {len(df)} fournisseurs analysés en {tt:.0f}s")
    log_event("ANALYSIS_RUN",uname,f"{len(df)} fournisseurs · {tt:.0f}s · Rouge:{n_r} Orange:{n_o} Vert:{n_v}")
    time.sleep(0.4); ph.empty()

    st.session_state.update({"results":res,"sc":sc100,"alv":alv,"nv":n_v,"no":n_o,"nr":n_r,
        "feats":feats,"shap_v":shap_v,"shap_df":shap_df,"labels":labels,"Xu2":Xu2,
        "ifs":ifs,"vs":vs,"tt":tt,"pv":p_sv,"po":p_so,"ncl":n_cl,"mask":mask,"df":df,
        "intel_cache":{}})

if "results" not in st.session_state: st.stop()

# ── LOAD SESSION ──────────────────────────────────────────────
res=st.session_state["results"]; sc100=st.session_state["sc"]; alv=st.session_state["alv"]
n_v=st.session_state["nv"]; n_o=st.session_state["no"]; n_r=st.session_state["nr"]
feats=st.session_state["feats"]; shap_v=st.session_state["shap_v"]; shap_df=st.session_state["shap_df"]
labels=st.session_state["labels"]; Xu2=st.session_state["Xu2"]; ifs=st.session_state["ifs"]
vs=st.session_state["vs"]; p_sv=st.session_state["pv"]; p_so=st.session_state["po"]
n_cl=st.session_state["ncl"]; mask=st.session_state["mask"]; df=st.session_state["df"]
intel_cache=st.session_state.get("intel_cache",{})
N=len(res); smoy=float(sc100.mean()); pv_=round(n_v/N*100); po__=round(n_o/N*100); pr_=round(n_r/N*100)

# ══════════════════════════════════════════════════════════════
#  KPI STRIP
# ══════════════════════════════════════════════════════════════
st.markdown(f"""<div class="kstrip">
  <div class="kc t au2"><div class="ki">🏭</div><div class="kl">Fournisseurs</div><div class="kv">{N}</div><div class="ks">Score moyen : {smoy:.1f}/100</div></div>
  <div class="kc g au2"><div class="ki">✓</div><div class="kl">Risque faible</div><div class="kv">{n_v}</div><div class="ks">{pv_}% du portefeuille</div></div>
  <div class="kc a au2"><div class="ki">⚠</div><div class="kl">Surveillance</div><div class="kv">{n_o}</div><div class="ks">{po__}% du portefeuille</div></div>
  <div class="kc r au2"><div class="ki">🚨</div><div class="kl">Action immédiate</div><div class="kv">{n_r}</div><div class="ks">{pr_}% du portefeuille</div></div>
  <div class="kc p au2"><div class="ki">📊</div><div class="kl">Score moyen IA</div><div class="kv">{smoy:.0f}</div><div class="ks">/ 100 · ML + APIs</div></div>
</div>""", unsafe_allow_html=True)

if pr_>20: sc_c,sc_i,sc_t,sb_b="cr","🚨","Situation Critique",f"{n_r} fournisseurs ({pr_}%) nécessitent une action immédiate. Plan de contingence requis."
elif pr_>10 or po__>30: sc_c,sc_i,sc_t,sb_b="wa","⚠️","Situation Préoccupante",f"{n_r} critiques et {n_o} en surveillance. Mesures correctives requises."
else: sc_c,sc_i,sc_t,sb_b="ok","✅","Portefeuille Sous Contrôle",f"Seulement {pr_}% critiques. Monitoring régulier suffisant."

st.markdown(f'<div class="sb {sc_c}"><div class="sb-i">{sc_i}</div><div><div class="sb-t">{sc_t}</div><div class="sb-b">{sb_b}</div></div><div class="sb-d">📅 {date.today().strftime("%d %b %Y")} · {N} fournisseurs · v4.0</div></div>',unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════════
T=st.tabs(["📊 Vue d'ensemble","🌐 Intelligence externe","🗺️ Cartographie","📋 Portefeuille","🔍 Fiche fournisseur","📈 Analyses avancées","💡 Insights IA","📄 Rapport exécutif"])
t_ov,t_int,t_map,t_port,t_fiche,t_an,t_ins,t_rep=T

# ─── TAB 1 — VUE D'ENSEMBLE ──────────────────────────────────
with t_ov:
    L,R=st.columns([3,2],gap="large")
    with L:
        fh=go.Figure(go.Histogram(x=sc100,nbinsx=40,opacity=0.9,
            marker=dict(color=sc100,colorscale=[[0,"#00D48C"],[0.38,"#FF8C2E"],[0.65,"#FF3358"],[1,"#CC0022"]],cmin=0,cmax=100,line=dict(color="rgba(0,0,0,0)",width=0)),
            hovertemplate="Score %{x:.0f}<br>%{y} fournisseurs<extra></extra>"))
        fh.add_vline(x=p_sv,line_dash="dash",line_color="#00D48C",line_width=1.5,annotation_text=f"Vert {p_sv}",annotation_font_color="#00D48C",annotation_font_size=9)
        fh.add_vline(x=p_so,line_dash="dash",line_color="#FF8C2E",line_width=1.5,annotation_text=f"Orange {p_so}",annotation_font_color="#FF8C2E",annotation_font_size=9)
        fh.add_vline(x=smoy,line_dash="dot",line_color="#7FA3FF",line_width=2,annotation_text=f"Moy. {smoy:.1f}",annotation_font_color="#7FA3FF",annotation_font_size=9)
        ct(fh,"Distribution des scores de risque",255); st.plotly_chart(fh,use_container_width=True)
        ca,cb_=st.columns(2)
        with ca:
            fd=go.Figure(go.Pie(labels=["Risque faible","Surveillance","Action immédiate"],values=[n_v,n_o,n_r],hole=0.67,
                marker=dict(colors=["#00D48C","#FF8C2E","#FF3358"],line=dict(color="#030509",width=3)),
                textinfo="label+percent",textfont=dict(size=9,family="Inter"),rotation=90))
            fd.add_annotation(x=0.5,y=0.5,showarrow=False,text=f"<b>{N}</b>",font=dict(size=22,color="#EEF2FF",family="Syne"))
            ct(fd,"Répartition",255); fd.update_layout(showlegend=False,margin=dict(l=0,r=0,t=30,b=0))
            st.plotly_chart(fd,use_container_width=True)
        with cb_:
            if "Secteur" in res.columns:
                sd=res.groupby("Secteur")["Score"].mean().sort_values().reset_index()
                fs=go.Figure(go.Bar(x=sd["Score"],y=sd["Secteur"],orientation="h",
                    marker=dict(color=sd["Score"],colorscale=[[0,"#003D28"],[0.4,"#00D48C"],[0.7,"#FF8C2E"],[1,"#FF3358"]],cmin=0,cmax=100),
                    text=sd["Score"].round(1),textposition="outside",textfont=dict(color="#8898B8",size=9)))
                ct(fs,"Score par secteur",255); fs.update_layout(yaxis=dict(tickfont=dict(size=9)))
                st.plotly_chart(fs,use_container_width=True)
            else:
                top8=res.nlargest(8,"Score"); ic="ID_Fournisseur" if "ID_Fournisseur" in res.columns else None
                yl=top8[ic].astype(str) if ic else top8.index.astype(str)
                ft=go.Figure(go.Bar(x=top8["Score"],y=yl,orientation="h",
                    marker=dict(color=top8["Score"],colorscale=[[0,"#003D28"],[0.4,"#00D48C"],[0.7,"#FF8C2E"],[1,"#FF3358"]],cmin=0,cmax=100),
                    text=top8["Score"].round(1),textposition="outside",textfont=dict(color="#8898B8",size=9)))
                ct(ft,"Top 8 risqués",255); st.plotly_chart(ft,use_container_width=True)
        dp=res.copy(); dp["_lbl"]=dp["Alerte"].map({"🟢 Vert":"Risque faible","🟠 Orange":"Surveillance","🔴 Rouge":"Action immédiate"})
        hc=[c for c in ["ID_Fournisseur","Secteur","Region_Maroc"] if c in dp.columns]
        fsc=px.scatter(dp,x="_u1",y="_u2",color="_lbl",
            color_discrete_map={"Risque faible":"#00D48C","Surveillance":"#FF8C2E","Action immédiate":"#FF3358"},
            size="Score",size_max=15,hover_data=hc+["Score","Priorité"],labels={"_u1":"","_u2":"","_lbl":"Niveau"})
        fsc.update_traces(marker=dict(opacity=0.82,line=dict(width=0.5,color="#030509")))
        ct(fsc,"Cartographie IA des fournisseurs — taille = niveau de risque",380)
        fsc.update_layout(legend=dict(orientation="h",y=-0.09,font=dict(color="#445068",size=9.5)),
            xaxis=dict(showticklabels=False,title=""),yaxis=dict(showticklabels=False,title=""))
        st.plotly_chart(fsc,use_container_width=True)
    with R:
        gc2=rc(smoy,p_sv,p_so)
        fg=go.Figure(go.Indicator(mode="gauge+number",value=smoy,
            number={"font":{"size":42,"family":"Syne","color":"#EEF2FF"},"suffix":"/100"},
            gauge={"axis":{"range":[0,100],"tickcolor":"#202C44","tickwidth":1,"tickfont":{"color":"#202C44","size":8}},
                   "bar":{"color":gc2,"thickness":0.26},"bgcolor":"#0C1220","borderwidth":0,
                   "steps":[{"range":[0,p_sv],"color":"rgba(0,212,140,0.05)"},{"range":[p_sv,p_so],"color":"rgba(255,140,46,0.05)"},{"range":[p_so,100],"color":"rgba(255,51,88,0.05)"}],
                   "threshold":{"line":{"color":gc2,"width":2},"thickness":0.8,"value":smoy}},
            title={"text":"Score de risque moyen","font":{"size":11,"family":"Inter","color":"#8898B8"}}))
        ct(fg,h=255); fg.update_layout(margin=dict(l=14,r=14,t=48,b=8)); st.plotly_chart(fg,use_container_width=True)
        st.markdown('<div class="card"><div class="card-t">🎯 Répartition par tranche</div>',unsafe_allow_html=True)
        for lbl,hi,lo,col in [("0–20 · Très faible",20,0,"#00D48C"),("21–40 · Faible",40,21,"#30E8A0"),
                                ("41–60 · Modéré",60,41,"#FF8C2E"),("61–80 · Élevé",80,61,"#FF5050"),("81–100 · Critique",101,81,"#FF3358")]:
            cnt=int(((sc100>=lo)&(sc100<hi)).sum()); pb=cnt/N*100
            st.markdown(f"""<div style='margin-bottom:8px'><div style='display:flex;justify-content:space-between;font-size:0.68rem;margin-bottom:3px'>
              <span style='color:#8898B8;font-weight:500'>{lbl}</span>
              <span style='color:{col};font-family:JetBrains Mono,monospace;font-size:0.65rem;font-weight:600'>{cnt} ({pb:.0f}%)</span></div>
              <div class='pw'><div class='pf' style='width:{pb:.1f}%;background:{col}'></div></div></div>""",unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)
        if shap_df is not None:
            st.markdown('<div class="card"><div class="card-t">⚡ Facteurs de risque (SHAP)</div>',unsafe_allow_html=True)
            for _,row in shap_df.head(p_shap_top).iterrows():
                p_=row["Pct"]; c_="#FF3358" if p_>10 else "#FF8C2E" if p_>5 else "#4F7CFF"
                st.markdown(f"""<div style='margin-bottom:8px'><div style='display:flex;justify-content:space-between;font-size:0.7rem;margin-bottom:3px'>
                  <span style='color:#EEF2FF;font-weight:500'>{row["Variable"]}</span>
                  <span style='color:{c_};font-family:JetBrains Mono,monospace;font-size:0.65rem;font-weight:600'>{p_:.1f}%</span></div>
                  <div class='pw'><div class='pf' style='width:{min(int(p_*3.5),100)}%;background:{c_}'></div></div></div>""",unsafe_allow_html=True)
            st.markdown("</div>",unsafe_allow_html=True)
    if "Secteur" in res.columns and "Region_Maroc" in res.columns:
        st.markdown("---")
        piv=res.pivot_table(values="Score",index="Secteur",columns="Region_Maroc",aggfunc="mean").round(1)
        fhm=go.Figure(go.Heatmap(z=piv.values,x=piv.columns.tolist(),y=piv.index.tolist(),
            colorscale=[[0,"#001F12"],[0.3,"#00D48C"],[0.65,"#FF8C2E"],[1,"#FF3358"]],zmin=0,zmax=100,
            text=piv.values.round(1),texttemplate="<b>%{text}</b>",textfont=dict(size=10,family="JetBrains Mono"),
            colorbar=dict(title="Score",tickfont=dict(color="#445068"))))
        ct(fhm,"Heatmap Secteur × Région",340); fhm.update_layout(yaxis=dict(autorange="reversed",tickfont=dict(size=9.5)),xaxis=dict(tickangle=-30,tickfont=dict(size=9.5)))
        st.plotly_chart(fhm,use_container_width=True)

# ─── TAB 2 — INTELLIGENCE EXTERNE ────────────────────────────
with t_int:
    st.markdown("""<div class="ab inf" style="margin-bottom:18px"><div class="ab-i">🌐</div>
      <div><div class="ab-t">Intelligence externe — APIs mondiales + Web Scraping</div>
      <div class="ab-b">OpenSanctions · World Bank APIs · Google News scraping · Enrichissement en temps réel comparable à EcoVadis, Exiger, Z2Data</div></div></div>""",unsafe_allow_html=True)

    ic="ID_Fournisseur" if "ID_Fournisseur" in res.columns else None
    opts_i=res.sort_values("Score",ascending=False)[ic].tolist() if ic else list(res.sort_values("Score",ascending=False).index)

    sc1,sc2=st.columns([2,1])
    with sc1:
        sel_i=st.selectbox("🔍 Sélectionner un fournisseur à enrichir",opts_i,
            format_func=lambda x: f"{'🔴' if res[res[ic]==x]['Alerte'].values[0]=='🔴 Rouge' else '🟠' if res[res[ic]==x]['Alerte'].values[0]=='🟠 Orange' else '🟢'} {x} — Score {res[res[ic]==x]['Score'].values[0]:.0f}/100" if ic else str(x),
            key="intel_sel")
    with sc2:
        fetch_btn=st.button("🔍 Analyser ce fournisseur",key="fetch_intel",type="primary")

    if fetch_btn and p_intel:
        idx_i=res[res[ic]==sel_i].index[0] if ic else sel_i
        lig_i=res.loc[idx_i]
        company=str(lig_i.get("Nom_Fournisseur",str(lig_i.get("ID_Fournisseur",sel_i))))
        country=str(lig_i.get("Region_Maroc","Maroc"))

        with st.spinner(f"🔍 Analyse intelligence externe de **{company}**…"):
            log_event("INTEL_FETCH",uname,f"{company} / {country}")
            intel=enrich_supplier_intelligence(company,country)
            ext_score=compute_external_risk_score(intel)
            intel["ext_score"]=ext_score
            intel_cache[str(sel_i)]=intel
            st.session_state["intel_cache"]=intel_cache

        if p_ai_narr:
            top_f=shap_df.head(3)["Variable"].tolist() if shap_df is not None else []
            with st.spinner("🤖 Génération de la narrative IA (Claude Sonnet 4)…"):
                narr=ai_supplier_narrative(
                    {"id":company,"sector":str(lig_i.get("Secteur","")),"region":country,"top_factors":top_f},
                    intel, float(lig_i["Score"])
                )
                st.session_state[f"narr_{sel_i}"]=narr

    # Display intel if available
    if str(sel_i) in intel_cache:
        intel=intel_cache[str(sel_i)]
        ext_score=intel.get("ext_score",0)

        ec1,ec2,ec3=st.columns(3)
        # Sanctions
        sanc=intel.get("sanctions",{})
        with ec1:
            if sanc.get("sanctioned"):
                st.markdown(f"""<div class="sanction-alert">
                  <div class="sanction-title">⛔ ALERTE SANCTIONS — OpenSanctions</div>
                  <div class="sanction-body">Ce fournisseur apparaît dans les bases de données de sanctions internationales.<br>
                  <b>Entités trouvées :</b> {', '.join(sanc.get('entities',[]))}</div>
                </div>""",unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="ab ok"><div class="ab-i">✅</div><div>
                  <div class="ab-t">Aucune sanction détectée</div>
                  <div class="ab-b">OpenSanctions — {sanc.get('hits',0)} correspondance(s). Aucune entité sanctionnée identifiée.</div>
                </div></div>""",unsafe_allow_html=True)

        # News
        news=intel.get("news",{})
        with ec2:
            kws=news.get("keywords_found",[])
            news_sc=news.get("risk_score",0)
            nc_="cr" if news_sc>50 else "wa" if news_sc>20 else "ok"
            kw_html="".join([f'<span class="ibadge red">{k}</span>' for k in kws]) if kws else '<span class="ibadge grn">Aucun signal négatif</span>'
            arts=news.get("articles",[])
            arts_html="".join([f"<div style='font-size:0.65rem;color:var(--t1);padding:3px 0;border-bottom:1px solid var(--b)'>{a.get('title','')[:80]}…</div>" for a in arts[:3]])
            st.markdown(f"""<div class="ab {nc_}"><div class="ab-i">📰</div><div style="width:100%">
              <div class="ab-t">Veille médiatique — Score {news_sc}/100</div>
              <div style="margin:5px 0">{kw_html}</div>
              <div style="margin-top:5px">{arts_html if arts_html else '<span style="font-size:0.65rem;color:var(--t2)">Aucun article récent trouvé</span>'}</div>
            </div></div>""",unsafe_allow_html=True)

        # Country risk
        cr=intel.get("country_risk",{})
        with ec3:
            cr_html="".join([f"<div style='display:flex;justify-content:space-between;font-size:0.65rem;padding:3px 0;border-bottom:1px solid var(--b)'><span style='color:var(--t1)'>{k}</span><span style='color:{'#00D48C' if v>0 else '#FF8C2E' if v>-0.5 else '#FF3358'};font-family:JetBrains Mono,monospace;font-weight:600'>{v:+.2f}</span></div>" for k,v in cr.items()])
            st.markdown(f"""<div class="card" style="height:100%"><div class="card-t">🌍 Risque pays (World Bank)</div>
              {cr_html if cr_html else '<span style="font-size:0.65rem;color:var(--t2)">Données non disponibles</span>'}
              <div style="margin-top:10px;padding-top:8px;border-top:1px solid var(--b);font-size:0.65rem;color:var(--t2)">Source: World Bank Governance Indicators · Échelle: -2.5 (faible) à +2.5 (fort)</div>
            </div>""",unsafe_allow_html=True)

        # Score composite external
        st.markdown(f"""<div class="ab {'cr' if ext_score>60 else 'wa' if ext_score>30 else 'ok'}" style="margin-top:12px">
          <div class="ab-i">🎯</div>
          <div><div class="ab-t">Score de risque externe — {ext_score:.0f}/100</div>
          <div class="ab-b">Calculé à partir de : sanctions ({sanc.get('hits',0)} hits) + veille médiatique ({news.get('risk_score',0)}/100) + gouvernance pays<br>
          <b>Timestamp :</b> {intel.get('ts','')}</div></div>
        </div>""",unsafe_allow_html=True)

        # AI Narrative
        narr=st.session_state.get(f"narr_{sel_i}","")
        if narr:
            st.markdown(f"""<div class="ai-box">
              <div class="ai-label">🤖 Claude Sonnet 4 · Narrative d'analyse</div>
              <div class="ai-text">{narr}</div>
            </div>""",unsafe_allow_html=True)

    elif not p_intel:
        st.markdown("""<div class="ab inf"><div class="ab-i">ℹ️</div>
          <div><div class="ab-t">Intelligence externe désactivée</div>
          <div class="ab-b">Activez "APIs & Scraping" dans la barre latérale pour enrichir les fournisseurs avec :<br>
          · <b>OpenSanctions</b> — vérification listes de sanctions internationales<br>
          · <b>World Bank APIs</b> — indicateurs de gouvernance pays<br>
          · <b>Google News scraping</b> — veille médiatique adverse news<br>
          · <b>Claude Sonnet 4</b> — narrative d'analyse IA (si API activée)</div></div>
        </div>""",unsafe_allow_html=True)

    # Bulk sanctions check (owner only)
    if role=="owner" and p_intel:
        st.markdown("---")
        st.markdown("##### 🔍 Vérification en masse — Top 5 fournisseurs critiques")
        if st.button("🔍 Vérifier les 5 fournisseurs les plus risqués",key="bulk_check"):
            top5=res.nlargest(5,"Score")
            for idx_b,row_b in top5.iterrows():
                cname=str(row_b.get("Nom_Fournisseur",row_b.get("ID_Fournisseur",f"Fournisseur {idx_b}")))
                with st.spinner(f"Vérification de {cname}…"):
                    s=fetch_open_sanctions(cname)
                    if s.get("sanctioned"):
                        st.markdown(f'<div class="sanction-alert"><div class="sanction-title">⛔ {cname} — SANCTIONNÉ</div><div class="sanction-body">Entités: {", ".join(s.get("entities",[]))}</div></div>',unsafe_allow_html=True)
                    else:
                        st.markdown(f'<span class="ibadge grn">✓ {cname} — Aucune sanction</span>',unsafe_allow_html=True)

# ─── TAB 3 — CARTOGRAPHIE ─────────────────────────────────────
with t_map:
    if "Region_Maroc" in res.columns:
        rdf=res.groupby("Region_Maroc").agg(Score_moy=("Score","mean"),N=("Score","count"),
            Critiques=("Alerte",lambda x:(x=="🔴 Rouge").sum()),Orange=("Alerte",lambda x:(x=="🟠 Orange").sum()),
            Verts=("Alerte",lambda x:(x=="🟢 Vert").sum())).reset_index()
        rdf["Score_moy"]=rdf["Score_moy"].round(1); rdf["Taux"]=(rdf["Critiques"]/rdf["N"]*100).round(1)
        c1,c2=st.columns([3,2],gap="large")
        with c1:
            fr=go.Figure(go.Bar(x=rdf["Score_moy"],y=rdf["Region_Maroc"],orientation="h",
                marker=dict(color=rdf["Score_moy"],colorscale=[[0,"#001F12"],[0.35,"#00D48C"],[0.65,"#FF8C2E"],[1,"#FF3358"]],cmin=0,cmax=100),
                text=[f"{s:.0f}" for s in rdf["Score_moy"]],textposition="outside",textfont=dict(color="#8898B8",size=10),
                customdata=rdf[["N","Critiques","Taux"]].values,
                hovertemplate="<b>%{y}</b><br>Score : %{x:.1f}<br>Total : %{customdata[0]}<br>🔴 : %{customdata[1]} (%{customdata[2]:.1f}%)<extra></extra>"))
            ct(fr,"Score moyen par région",400); fr.update_layout(yaxis=dict(autorange="reversed",tickfont=dict(size=10)))
            st.plotly_chart(fr,use_container_width=True)
        with c2:
            fst=go.Figure()
            for lbl,col,key in [("Action immédiate","#FF3358","Critiques"),("Surveillance","#FF8C2E","Orange"),("Risque faible","#00D48C","Verts")]:
                fst.add_trace(go.Bar(name=lbl,x=rdf["Region_Maroc"],y=rdf[key],marker_color=col))
            fst.update_layout(barmode="stack"); ct(fst,"Composition par région",400)
            fst.update_layout(legend=dict(orientation="h",y=-0.25,font=dict(color="#445068",size=9.5)),xaxis=dict(tickangle=-35,tickfont=dict(size=8.5)))
            st.plotly_chart(fst,use_container_width=True)
        rd=rdf.rename(columns={"Region_Maroc":"Région","Score_moy":"Score moyen","N":"Total","Critiques":"🔴","Orange":"🟠","Verts":"🟢","Taux":"% Critique"})
        rd["Statut"]=rd["Score moyen"].apply(lambda s:"🔴 Critique" if s>p_so else "🟠 Vigilance" if s>p_sv else "🟢 Stable")
        st.dataframe(rd.sort_values("Score moyen",ascending=False),use_container_width=True,hide_index=True)
        if "Secteur" in res.columns:
            tdf=res.groupby(["Region_Maroc","Secteur"]).agg(Score=("Score","mean"),Count=("Score","count")).reset_index(); tdf["Score"]=tdf["Score"].round(1)
            ftm=px.treemap(tdf,path=["Region_Maroc","Secteur"],values="Count",color="Score",
                color_continuous_scale=[[0,"#001F12"],[0.35,"#00D48C"],[0.65,"#FF8C2E"],[1,"#FF3358"]],range_color=[0,100])
            ftm.update_traces(textinfo="label+value",textfont=dict(family="Inter",size=11))
            ct(ftm,"Treemap — Taille = nb fournisseurs · Couleur = score de risque",420); st.plotly_chart(ftm,use_container_width=True)
    else:
        st.info("ℹ️ Ajoutez une colonne `Region_Maroc` pour activer la cartographie géographique.")
        if "Secteur" in res.columns:
            tdf=res.groupby("Secteur").agg(Score=("Score","mean"),Count=("Score","count")).reset_index()
            ftm=px.treemap(tdf,path=["Secteur"],values="Count",color="Score",
                color_continuous_scale=[[0,"#001F12"],[0.35,"#00D48C"],[0.65,"#FF8C2E"],[1,"#FF3358"]],range_color=[0,100])
            ct(ftm,"Treemap par secteur",380); st.plotly_chart(ftm,use_container_width=True)

# ─── TAB 4 — PORTEFEUILLE ─────────────────────────────────────
with t_port:
    fc_=st.columns(4)
    am={"🔴 Action immédiate":"🔴 Rouge","🟠 Surveillance":"🟠 Orange","🟢 Risque faible":"🟢 Vert"}
    sel_al=fc_[0].multiselect("Niveau",list(am.keys()),default=["🔴 Action immédiate","🟠 Surveillance"])
    smin=fc_[1].slider("Score min",0,100,0); smax=fc_[2].slider("Score max",0,100,100)
    raw_al=[am[s] for s in sel_al]; sel_se="Tous"
    if "Secteur" in res.columns:
        sl=["Tous"]+sorted(res["Secteur"].dropna().unique().tolist()); sel_se=fc_[3].selectbox("Secteur",sl)
    dff=res[res["Alerte"].isin(raw_al)&(res["Score"]>=smin)&(res["Score"]<=smax)].copy()
    if sel_se!="Tous" and "Secteur" in dff.columns: dff=dff[dff["Secteur"]==sel_se]
    dff=dff.sort_values("Score",ascending=False)

    # Show sanctions hits if available
    if intel_cache:
        dff["_Sanctions"]=[intel_cache.get(str(r.get(ic,i)),{}).get("sanctions",{}).get("hits","-") for i,r in dff.iterrows()]

    st.markdown(f"<div style='font-size:0.68rem;color:#202C44;margin-bottom:10px'><b style='color:#8898B8'>{len(dff)}</b> fournisseurs sur {N}</div>",unsafe_allow_html=True)
    sc_cols=[c for c in ["ID_Fournisseur","Nom_Fournisseur","Secteur","Region_Maroc","Alerte","Score","Priorité","_sIF","_sVAE","_topF","_Sanctions"] if c in dff.columns]
    disp=dff[sc_cols].copy(); disp.columns=[c.replace("_sIF","Score IF").replace("_sVAE","Score VAE").replace("_topF","Facteur clé").replace("_Sanctions","Sanctions") for c in disp.columns]
    st.dataframe(disp,use_container_width=True,height=400,hide_index=True,
        column_config={"Score":st.column_config.ProgressColumn("Score",min_value=0,max_value=100,format="%.1f"),
                       "Score IF":st.column_config.ProgressColumn("Score IF",min_value=0,max_value=100,format="%.1f"),
                       "Score VAE":st.column_config.ProgressColumn("Score VAE",min_value=0,max_value=100,format="%.1f")})
    e1,e2,e3=st.columns(3)
    with e1:
        fc__=res.drop(columns=[c for c in res.columns if c.startswith("_")],errors="ignore").to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Tout le portefeuille",data=fc__,file_name=f"SupplyGuard_{date.today().strftime('%Y%m%d')}.csv",mime="text/csv",use_container_width=True)
    with e2:
        sc__=dff.drop(columns=[c for c in dff.columns if c.startswith("_")],errors="ignore").to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Sélection filtrée",data=sc__,file_name=f"Selection_{date.today().strftime('%Y%m%d')}.csv",mime="text/csv",use_container_width=True)
    with e3:
        r__=res[res["Alerte"]=="🔴 Rouge"].drop(columns=[c for c in res.columns if c.startswith("_")],errors="ignore").to_csv(index=False).encode("utf-8-sig")
        st.download_button("🚨 Alertes critiques",data=r__,file_name=f"Critiques_{date.today().strftime('%Y%m%d')}.csv",mime="text/csv",use_container_width=True)

# ─── TAB 5 — FICHE FOURNISSEUR ────────────────────────────────
with t_fiche:
    ic_="ID_Fournisseur" if "ID_Fournisseur" in res.columns else None
    os_=res.sort_values("Score",ascending=False); opts=os_[ic_].tolist() if ic_ else list(os_.index)
    def fmt(x):
        if not ic_: return str(x)
        r_=res[res[ic_]==x]; al_=r_["Alerte"].values[0]; sc_=r_["Score"].values[0]
        em_="🔴" if "Rouge" in al_ else "🟠" if "Orange" in al_ else "🟢"
        return f"{em_} {x}  —  {sc_:.0f}/100"
    sel=st.selectbox("🔍 Sélectionnez un fournisseur",opts,format_func=fmt,key="fiche")
    idx=res[res[ic_]==sel].index[0] if ic_ else sel
    lig=res.loc[idx]; scv=float(lig["Score"]); alv_=str(lig["Alerte"]); fcl=int(lig["_cluster"])
    fid=str(lig.get("ID_Fournisseur",f"#{idx}")); fsec=str(lig.get("Secteur","N/A")); freg=str(lig.get("Region_Maroc","N/A"))
    al_c=rcls(scv,p_sv,p_so); al_l="Action immédiate" if "Rouge" in alv_ else "Sous surveillance" if "Orange" in alv_ else "Risque faible"
    al_i="🔴" if "Rouge" in alv_ else "🟠" if "Orange" in alv_ else "🟢"; scol=rc(scv,p_sv,p_so)

    # Check if we have intel for this supplier
    intel_f=intel_cache.get(str(sel),{})
    sanc_f=intel_f.get("sanctions",{}); ext_sc=intel_f.get("ext_score",None)

    # Header with sanctions badge
    sanc_html=""
    if sanc_f.get("sanctioned"): sanc_html='<span class="ibadge red">⛔ SANCTIONNÉ</span>'
    elif sanc_f: sanc_html='<span class="ibadge grn">✓ Non sanctionné</span>'

    st.markdown(f"""<div class="ab {al_c}" style="margin-bottom:18px;padding:16px 20px">
      <div class="ab-i" style="font-size:1.7rem">{al_i}</div>
      <div style="flex:1">
        <div style="display:flex;align-items:baseline;gap:11px;flex-wrap:wrap">
          <span style="font-family:'Syne',sans-serif;font-size:1.25rem;font-weight:700;color:#EEF2FF">{fid}</span>
          <span style="font-size:0.62rem;font-weight:700;padding:3px 9px;border-radius:20px;border:1px solid;color:{'#FF3358' if 'Rouge' in alv_ else '#FF8C2E' if 'Orange' in alv_ else '#00D48C'};background:{'rgba(255,51,88,0.1)' if 'Rouge' in alv_ else 'rgba(255,140,46,0.1)' if 'Orange' in alv_ else 'rgba(0,212,140,0.08)'};">{al_l}</span>
          {sanc_html}
          {f'<span class="ibadge pur">Ext. {ext_sc:.0f}/100</span>' if ext_sc is not None else ''}
        </div>
        <div style="font-size:0.68rem;color:#445068;margin-top:3px">{fsec} · {freg} · {"Comportement atypique" if fcl==-1 else f"Groupe {fcl}"}</div>
      </div>
      <div style="text-align:right;flex-shrink:0"><div style="font-family:'JetBrains Mono',monospace;font-size:2.5rem;font-weight:600;color:{scol};line-height:1">{scv:.0f}</div><div style="font-size:0.6rem;color:#202C44">/ 100</div></div>
    </div>""",unsafe_allow_html=True)

    dm=st.columns(4)
    dm[0].metric("Score ML",f"{scv:.1f}/100"); dm[1].metric("Score IF",f"{float(lig['_sIF']):.1f}/100",delta="⚠️" if float(lig['_sIF'])>50 else "✓")
    dm[2].metric("Score VAE",f"{float(lig['_sVAE']):.1f}/100",delta="⚠️" if float(lig['_sVAE'])>50 else "✓")
    dm[3].metric("Score externe",f"{ext_sc:.0f}/100" if ext_sc else "—",delta="Activer APIs" if not ext_sc else ("⚠️" if ext_sc>40 else "✓"))
    st.markdown("---")
    fl,fr=st.columns([3,2],gap="large")
    with fl:
        st.markdown("#### 🎯 Facteurs d'influence (SHAP)")
        if shap_v is not None:
            pos=res.index.get_loc(idx); sv=shap_v[pos]; top8=np.argsort(np.abs(sv))[::-1][:8]; tot=np.abs(sv).sum()+1e-10
            aggv=[feats[j] for j in top8 if sv[j]>0]; redv=[feats[j] for j in top8 if sv[j]<0]
            for rk,j in enumerate(top8,1):
                ct_=abs(sv[j])/tot*100; up=sv[j]>0; col_="#FF3358" if up else "#00D48C"; dir_="↑ Aggrave" if up else "↓ Réduit"
                vn=feats[j]
                try: vb=round(float(res.loc[idx,vn]),2)
                except: vb="N/A"
                st.markdown(f"""<div style="background:#0C1220;border:1px solid var(--b);border-radius:var(--rs);padding:9px 12px;margin-bottom:6px">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
                    <span style="font-size:0.75rem;font-weight:600;color:#EEF2FF">{rk}. {vn}</span>
                    <span style="font-family:JetBrains Mono,monospace;font-size:0.68rem;color:{col_};font-weight:600">{ct_:.1f}%</span></div>
                  <div class="pw"><div class="pf" style="width:{min(int(ct_*4.5),100)}%;background:{col_}"></div></div>
                  <div style="display:flex;justify-content:space-between;margin-top:2px">
                    <span style="font-size:0.62rem;color:{col_}">{dir_}</span>
                    <span style="font-size:0.62rem;color:#202C44;font-family:JetBrains Mono,monospace">val: {vb}</span>
                  </div></div>""",unsafe_allow_html=True)
            if aggv or redv:
                st.markdown(f"""<div class="ab inf" style="margin-top:10px"><div class="ab-i">💡</div><div>
                  <div class="ab-t">Actions recommandées</div>
                  <div class="ab-b">{"Aggravent le risque : " + ", ".join([f"<b>{v}</b>" for v in aggv[:3]]) if aggv else ""}
                  {"<br>Réduisent le risque : " + ", ".join([f"<b>{v}</b>" for v in redv[:3]]) if redv else ""}
                  <br>→ Priorité d'action : <b>{aggv[0] if aggv else "indicateurs clés"}</b></div></div></div>""",unsafe_allow_html=True)

        # Intelligence externe si disponible
        if intel_f:
            st.markdown("#### 🌐 Intelligence externe")
            news_f=intel_f.get("news",{})
            kws=news_f.get("keywords_found",[])
            if kws: st.markdown("**Signaux adverse news :** "+"".join([f'<span class="ibadge red">{k}</span>' for k in kws]),unsafe_allow_html=True)
            cr_f=intel_f.get("country_risk",{})
            if cr_f:
                avg=np.mean(list(cr_f.values()))
                gov_col="#00D48C" if avg>0 else "#FF8C2E" if avg>-0.5 else "#FF3358"
                st.markdown(f"**Gouvernance pays :** Score moyen <span style='color:{gov_col};font-weight:700;font-family:JetBrains Mono'>{avg:+.2f}</span>",unsafe_allow_html=True)
            narr_f=st.session_state.get(f"narr_{sel}","")
            if narr_f:
                st.markdown(f"""<div class="ai-box" style="margin-top:10px">
                  <div class="ai-label">🤖 Analyse IA — Claude Sonnet 4</div>
                  <div class="ai-text">{narr_f}</div>
                </div>""",unsafe_allow_html=True)
        else:
            st.info("💡 Allez dans l'onglet 'Intelligence externe' pour enrichir ce fournisseur avec les APIs mondiales.")

    with fr:
        rv=[v for v in ["OTD_Pct","Altman_ZScore","Score_ESG","Stabilite_Politique","_sIF","Current_Ratio","Dependance_Mono"] if v in res.columns]
        if len(rv)>=3:
            st.markdown("#### 📡 Profil radar")
            rvl=[v.replace("_sIF","IF Score") for v in rv]; vnr=[]
            for v in rv:
                dc=res[v].dropna(); vnr.append(float(np.clip((float(res.loc[idx,v])-dc.min())/(dc.max()-dc.min()+1e-10),0,1)*100))
            frad=go.Figure(go.Scatterpolar(r=vnr+[vnr[0]],theta=rvl+[rvl[0]],fill="toself",
                fillcolor=f"rgba({'255,51,88' if 'Rouge' in alv_ else '255,140,46' if 'Orange' in alv_ else '0,212,140'},0.08)",
                line=dict(color=scol,width=2.5),marker=dict(color="#EEF2FF",size=5)))
            frad.update_layout(paper_bgcolor="rgba(0,0,0,0)",polar=dict(bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True,range=[0,100],gridcolor="#1B2540",tickfont=dict(color="#202C44",size=7)),
                angularaxis=dict(tickfont=dict(color="#445068",size=9),gridcolor="#1B2540")),
                height=285,showlegend=False,margin=dict(l=16,r=16,t=16,b=16),font=dict(family="Inter",color="#445068"))
            st.plotly_chart(frad,use_container_width=True)
        st.markdown("#### ✅ Plan d'action")
        aggv_l=[]
        if shap_v is not None:
            pos=res.index.get_loc(idx); sv=shap_v[pos]; t5=np.argsort(np.abs(sv))[::-1][:5]; aggv_l=[feats[j] for j in t5 if sv[j]>0]
        vc=aggv_l[0] if aggv_l else "indicateurs clés"
        # Escalate if sanctioned
        if sanc_f.get("sanctioned"):
            acts=["🚨 SUSPENDRE immédiatement les commandes","Alerter la direction juridique","Vérifier tous les contrats en cours",f"Audit complet de conformité : <b>{vc}</b>","Identifier un fournisseur de remplacement d'urgence"]
            ab_="cr"
        elif "Rouge" in alv_: acts=["Réunion de crise sous 72h","Activation plan de contingence","Identification alternatives",f"Audit ciblé : <b>{vc}</b>","Réduction volumes si nécessaire"]; ab_="cr"
        elif "Orange" in alv_: acts=["Audit planifié ce mois","Reporting hebdomadaire",f"Surveiller : <b>{vc}</b>","Plan de continuité préventif"]; ab_="wa"
        else: acts=["Suivi mensuel standard","Revue trimestrielle",f"Monitorer : <b>{vc}</b>","Peut servir de référence"]; ab_="ok"
        col_ab={"cr":"#FF3358","wa":"#FF8C2E","ok":"#00D48C"}[ab_]
        rows="".join([f"<div style='display:flex;gap:7px;padding:5px 0;border-bottom:1px solid rgba(255,255,255,0.04)'><span style='color:{col_ab};font-weight:700;font-size:0.7rem'>{i+1}.</span><span style='font-size:0.68rem;color:#8898B8;line-height:1.5'>{a}</span></div>" for i,a in enumerate(acts)])
        st.markdown(f'<div class="ab {ab_}" style="flex-direction:column;gap:0;padding:11px 14px">{rows}</div>',unsafe_allow_html=True)
        if fcl!=-1 and mask.sum()>5:
            cl_sc=sc100[labels==fcl]; cl_m=cl_sc.mean(); pct__=float(np.sum(cl_sc<scv)/len(cl_sc)*100)
            st.markdown(f"""<div style='background:#0C1220;border:1px solid #1B2540;border-radius:var(--rs);padding:11px 14px;margin-top:8px'>
              <div style='font-size:0.58rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:#202C44;margin-bottom:8px'>Position dans le groupe ({len(cl_sc)} pairs)</div>
              <div style='display:flex;gap:18px'>
                <div style='text-align:center'><div style='font-family:JetBrains Mono,monospace;font-size:1.25rem;color:{scol}'>{scv:.0f}</div><div style='font-size:0.58rem;color:#202C44'>Ce fournisseur</div></div>
                <div style='text-align:center'><div style='font-family:JetBrains Mono,monospace;font-size:1.25rem;color:#445068'>{cl_m:.0f}</div><div style='font-size:0.58rem;color:#202C44'>Moy. groupe</div></div>
                <div style='text-align:center'><div style='font-family:JetBrains Mono,monospace;font-size:1.25rem;color:#7FA3FF'>{pct__:.0f}e</div><div style='font-size:0.58rem;color:#202C44'>Percentile</div></div>
              </div></div>""",unsafe_allow_html=True)
    st.markdown("---")
    fc___=res.loc[[idx]].drop(columns=[c for c in res.columns if c.startswith("_")],errors="ignore").to_csv(index=False).encode("utf-8-sig")
    st.download_button(f"⬇️ Fiche de {fid}",data=fc___,file_name=f"Fiche_{fid}_{date.today().strftime('%Y%m%d')}.csv",mime="text/csv",use_container_width=True)

# ─── TAB 6 — ANALYSES AVANCÉES ────────────────────────────────
with t_an:
    a1,a2,a3=st.tabs(["🔗 Corrélations","🔄 Comparaisons","📉 Distributions"])
    with a1:
        nf=[f for f in feats if res[f].notna().sum()>N*0.5][:20]
        if len(nf)>=3:
            corr=res[nf].corr().round(2)
            fcor=go.Figure(go.Heatmap(z=corr.values,x=corr.columns.tolist(),y=corr.index.tolist(),
                colorscale=[[0,"#FF3358"],[0.5,"#0C1220"],[1,"#4F7CFF"]],zmid=0,zmin=-1,zmax=1,
                text=corr.values.round(2),texttemplate="%{text}",textfont=dict(size=7,family="JetBrains Mono"),
                colorbar=dict(title="r",tickfont=dict(color="#445068"))))
            ct(fcor,"Matrice de corrélation",480); fcor.update_layout(yaxis=dict(autorange="reversed",tickfont=dict(size=8)),xaxis=dict(tickangle=-40,tickfont=dict(size=8)))
            st.plotly_chart(fcor,use_container_width=True)
    with a2:
        nc=[f for f in feats[:14] if res[f].notna().sum()>10]
        if nc:
            dn=res[nc+["Alerte"]].copy()
            for f in nc:
                mn,mx=dn[f].min(),dn[f].max()
                if mx>mn: dn[f]=(dn[f]-mn)/(mx-mn)*100
            fr2=go.Figure()
            for al,col,nm in [("🟢 Vert","#00D48C","Risque faible"),("🟠 Orange","#FF8C2E","Surveillance"),("🔴 Rouge","#FF3358","Action immédiate")]:
                sub=dn[dn["Alerte"]==al][nc]
                if len(sub)>0:
                    mv=sub.mean().values; r__=int(col[1:3],16); g__=int(col[3:5],16); b__=int(col[5:7],16)
                    fr2.add_trace(go.Scatterpolar(r=mv.tolist()+[mv[0]],theta=nc+[nc[0]],fill="toself",name=nm,
                        fillcolor=f"rgba({r__},{g__},{b__},0.08)",line=dict(color=col,width=2)))
            fr2.update_layout(paper_bgcolor="rgba(0,0,0,0)",polar=dict(bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True,range=[0,100],gridcolor="#1B2540",tickfont=dict(color="#202C44",size=7)),
                angularaxis=dict(tickfont=dict(color="#445068",size=8.5),gridcolor="#1B2540")),
                height=420,legend=dict(orientation="h",y=-0.1,font=dict(color="#445068",size=9.5)),font=dict(family="Inter"),
                title=dict(text="Profils comparatifs par niveau",font=dict(size=11,color="#8898B8")))
            st.plotly_chart(fr2,use_container_width=True)
        if "Secteur" in res.columns:
            fbox=px.box(res,x="Secteur",y="Score",color="Alerte",
                color_discrete_map={"🟢 Vert":"#00D48C","🟠 Orange":"#FF8C2E","🔴 Rouge":"#FF3358"},points="outliers",
                labels={"Alerte":"Niveau","Score":"Score de risque"})
            ct(fbox,"Distribution par secteur",360)
            fbox.update_layout(legend=dict(orientation="h",y=-0.2,font=dict(color="#445068",size=9.5)),xaxis=dict(tickangle=-30,tickfont=dict(size=9)))
            st.plotly_chart(fbox,use_container_width=True)
    with a3:
        cv1,cv2=st.columns(2)
        with cv1:
            fv=go.Figure()
            for al,col,nm in [("🟢 Vert","#00D48C","Risque faible"),("🟠 Orange","#FF8C2E","Surveillance"),("🔴 Rouge","#FF3358","Action immédiate")]:
                sub=sc100[alv==al]
                if len(sub)>2:
                    r__=int(col[1:3],16); g__=int(col[3:5],16); b__=int(col[5:7],16)
                    fv.add_trace(go.Violin(y=sub,name=nm,fillcolor=f"rgba({r__},{g__},{b__},0.1)",line_color=col,box_visible=True,meanline_visible=True))
            ct(fv,"Violin — distributions",340); fv.update_layout(violingap=0.3,violinmode="overlay",showlegend=True,legend=dict(orientation="h",y=-0.15,font=dict(color="#445068",size=9.5)))
            st.plotly_chart(fv,use_container_width=True)
        with cv2:
            pvals=np.percentile(sc100,[5,10,25,50,75,90,95]); plbls=["P5","P10","P25","Médiane","P75","P90","P95"]
            fpct=go.Figure(go.Bar(x=plbls,y=pvals,marker=dict(color=pvals,colorscale=[[0,"#001F12"],[0.4,"#00D48C"],[0.7,"#FF8C2E"],[1,"#FF3358"]],cmin=0,cmax=100),
                text=[f"{v:.1f}" for v in pvals],textposition="outside",textfont=dict(color="#8898B8",size=9.5)))
            ct(fpct,"Percentiles du score",340); st.plotly_chart(fpct,use_container_width=True)

# ─── TAB 7 — INSIGHTS IA ──────────────────────────────────────
with t_ins:
    # AI Portfolio Summary
    if p_ai_narr:
        if st.button("🤖 Générer la synthèse IA du portefeuille (Claude Sonnet 4)",key="ai_port"):
            top_sec=res.groupby("Secteur")["Score"].mean().nlargest(3).index.tolist() if "Secteur" in res.columns else []
            top_reg=res.groupby("Region_Maroc")["Score"].mean().nlargest(3).index.tolist() if "Region_Maroc" in res.columns else []
            with st.spinner("🤖 Claude Sonnet 4 analyse votre portefeuille…"):
                narr_p=ai_portfolio_summary(N,n_r,n_o,n_v,smoy,top_sec,top_reg)
                st.session_state["narr_portfolio"]=narr_p
        narr_p=st.session_state.get("narr_portfolio","")
        if narr_p:
            st.markdown(f"""<div class="ai-box">
              <div class="ai-label">🤖 Claude Sonnet 4 · Synthèse exécutive IA du portefeuille</div>
              <div class="ai-text">{narr_p}</div>
            </div>""",unsafe_allow_html=True)

    # Auto-generated insights
    ins_list=[]
    tr=res.nlargest(1,"Score")
    if len(tr)>0:
        tid=str(tr.iloc[0].get("ID_Fournisseur",f"#{tr.index[0]}")); tsc=tr.iloc[0]["Score"]
        ins_list.append(("🚨","Fournisseur le plus à risque",f"<b>{tid}</b> : score {tsc:.0f}/100. Attention prioritaire.",True))
    nb_noise=N-int(mask.sum())
    if nb_noise>0: ins_list.append(("⚡","Comportements atypiques",f"<b>{nb_noise}</b> fournisseur{'s' if nb_noise>1 else ''} avec profil non classifiable — surveillance prioritaire.",True))
    corr_iv=float(np.corrcoef(ifs,vs)[0,1])
    ins_list.append(("✅" if corr_iv>0.7 else "🔍","Convergence détecteurs",f"Corrélation IF↔VAE : r={corr_iv:.2f}. {'Alertes robustes et confirmées.' if corr_iv>0.7 else 'Signaux complémentaires — examiner les divergences.'}",corr_iv<=0.7))
    if "Secteur" in res.columns:
        se_r=res.groupby("Secteur")["Score"].mean(); ws=se_r.idxmax()
        ins_list.append(("📊","Secteur le plus exposé",f"<b>{ws}</b> : score moyen {se_r[ws]:.1f}/100.",True))
    if "Region_Maroc" in res.columns:
        rg_r=res.groupby("Region_Maroc")["Score"].mean(); wr=rg_r.idxmax()
        ins_list.append(("🌍","Région la plus exposée",f"<b>{wr}</b> concentre les fournisseurs les plus risqués ({rg_r[wr]:.1f}/100).",True))
    if np.std(sc100)<10: ins_list.append(("📐","Portefeuille homogène",f"Faible dispersion (σ={np.std(sc100):.1f}). Risques uniformément distribués.",False))
    elif np.std(sc100)>25: ins_list.append(("📐","Portefeuille hétérogène",f"Forte dispersion (σ={np.std(sc100):.1f}). Grandes disparités de risque.",True))
    if shap_df is not None and len(shap_df)>0:
        tf=shap_df.iloc[0]; ins_list.append(("🎯","Variable la plus impactante",f"<b>{tf['Variable']}</b> explique {tf['Pct']:.1f}% des scores de risque.",False))
    # Sanctions summary
    n_sanc=sum(1 for v in intel_cache.values() if v.get("sanctions",{}).get("sanctioned"))
    if n_sanc>0: ins_list.append(("⛔","Sanctions détectées",f"<b>{n_sanc} fournisseur{'s' if n_sanc>1 else ''}</b> apparaissent dans les listes de sanctions internationales (OpenSanctions). Action légale requise.",True))

    for ico,title,body,_ in ins_list:
        st.markdown(f'<div style="background:#0C1220;border:1px solid var(--b);border-radius:var(--rs);padding:12px 15px;margin-bottom:8px;display:flex;gap:11px"><div style="font-size:1rem;flex-shrink:0">{ico}</div><div><div style="font-size:0.75rem;font-weight:600;color:#EEF2FF;margin-bottom:2px">{title}</div><div style="font-size:0.68rem;color:#8898B8;line-height:1.6">{body}</div></div></div>',unsafe_allow_html=True)
    st.markdown("---")
    bc1,bc2=st.columns(2); idc="ID_Fournisseur" if "ID_Fournisseur" in res.columns else None
    with bc1:
        st.markdown('<div class="card"><div class="card-t">🔴 Top 10 risqués</div>',unsafe_allow_html=True)
        for i,(_,row) in enumerate(res.nlargest(10,"Score").iterrows(),1):
            fd_=str(row[idc]) if idc else f"#{row.name}"; sc_=row["Score"]; col_=rc(sc_,p_sv,p_so)
            sanc_ico="⛔" if intel_cache.get(str(row.get(idc,row.name)),{}).get("sanctions",{}).get("sanctioned") else ""
            st.markdown(f'<div style="display:flex;align-items:center;padding:8px 0;border-bottom:1px solid var(--b);gap:11px"><div style="font-family:JetBrains Mono,monospace;font-size:0.68rem;color:#202C44;min-width:22px">{i:02d}</div><div style="flex:1;font-size:0.76rem;font-weight:500;color:#EEF2FF">{fd_} {sanc_ico}</div><div style="width:90px;background:#1B2540;border-radius:3px;height:4px"><div style="height:4px;border-radius:3px;width:{int(sc_)}%;background:{col_}"></div></div><div style="font-family:JetBrains Mono,monospace;font-size:0.68rem;color:{col_};min-width:32px;text-align:right">{sc_:.0f}</div></div>',unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)
    with bc2:
        st.markdown('<div class="card"><div class="card-t">🟢 Top 10 stables</div>',unsafe_allow_html=True)
        for i,(_,row) in enumerate(res.nsmallest(10,"Score").iterrows(),1):
            fd_=str(row[idc]) if idc else f"#{row.name}"; sc_=row["Score"]; col_=rc(sc_,p_sv,p_so)
            st.markdown(f'<div style="display:flex;align-items:center;padding:8px 0;border-bottom:1px solid var(--b);gap:11px"><div style="font-family:JetBrains Mono,monospace;font-size:0.68rem;color:#202C44;min-width:22px">{i:02d}</div><div style="flex:1;font-size:0.76rem;font-weight:500;color:#EEF2FF">{fd_}</div><div style="width:90px;background:#1B2540;border-radius:3px;height:4px"><div style="height:4px;border-radius:3px;width:{int(sc_)}%;background:{col_}"></div></div><div style="font-family:JetBrains Mono,monospace;font-size:0.68rem;color:{col_};min-width:32px;text-align:right">{sc_:.0f}</div></div>',unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)

# ─── TAB 8 — RAPPORT EXÉCUTIF ─────────────────────────────────
with t_rep:
    TODAY=date.today().strftime("%d %B %Y")
    if pr_>20: nlbl,ncls="CRITIQUE","cr"
    elif pr_>10 or po__>30: nlbl,ncls="PRÉOCCUPANT","wa"
    else: nlbl,ncls="MAÎTRISÉ","ok"
    if pr_>20: syn=f"Situation <b>critique</b> : {n_r} fournisseurs ({pr_}%) requièrent une action immédiate."
    elif pr_>10: syn=f"Situation <b>préoccupante</b> : {n_r} critiques et {n_o} en surveillance."
    else: syn=f"Portefeuille <b>sous contrôle</b> : seulement {pr_}% critiques."
    gcol3=rc(smoy,p_sv,p_so)
    n_sanc_rep=sum(1 for v in intel_cache.values() if v.get("sanctions",{}).get("sanctioned"))

    st.markdown(f"""<div style='background:#070B14;border:1px solid rgba(79,124,255,0.1);border-radius:16px;padding:30px 34px;margin-bottom:18px'>
      <div style='display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:16px'>
        <div>
          <div style='font-size:0.56rem;font-weight:700;letter-spacing:0.14em;text-transform:uppercase;color:#202C44;margin-bottom:9px'>CONFIDENTIEL · RAPPORT EXÉCUTIF</div>
          <h2 style='font-family:"Syne",sans-serif;font-size:1.75rem;font-weight:800;color:#EEF2FF;letter-spacing:-0.04em;margin-bottom:7px'>Analyse du Portefeuille<br>Fournisseurs</h2>
          <div style='font-size:0.73rem;color:#445068'>{TODAY} · {N} fournisseurs · {len(feats)} indicateurs · IA + APIs mondiales</div>
          <div style='font-size:0.65rem;color:#202C44;margin-top:3px'>Rapport généré par : {uname} ({udisplay}) · Université Mohammed V · FSJES Agdal · M.I.E.L 2025–26</div>
        </div>
        <div style='text-align:right'>
          <div style='font-size:0.58rem;color:#202C44;margin-bottom:3px'>Score portefeuille</div>
          <div style='font-family:"Syne",sans-serif;font-size:3rem;font-weight:800;color:{gcol3};line-height:1'>{smoy:.0f}</div>
          <div style='font-size:0.68rem;color:#202C44'>/ 100 · <b style="color:{'#FF3358' if ncls=='cr' else '#FF8C2E' if ncls=='wa' else '#00D48C'}">{nlbl}</b></div>
        </div>
      </div></div>""",unsafe_allow_html=True)

    # AI summary if available
    narr_p=st.session_state.get("narr_portfolio","")
    if narr_p:
        st.markdown(f"""<div class="ai-box" style="margin-bottom:16px">
          <div class="ai-label">🤖 Claude Sonnet 4 · Analyse exécutive IA</div>
          <div class="ai-text">{narr_p}</div>
        </div>""",unsafe_allow_html=True)

    st.markdown(f"""<div style='border-left:2px solid #4F7CFF;padding:11px 16px;margin:0 0 14px;background:rgba(79,124,255,0.04);border-radius:0 8px 8px 0'>
      <div style='font-size:0.72rem;font-weight:700;color:#7FA3FF;margin-bottom:4px'>01 — Synthèse</div>
      <div style='font-size:0.72rem;color:#8898B8;line-height:1.75'>{syn}</div></div>""",unsafe_allow_html=True)

    if n_sanc_rep>0:
        st.markdown(f"""<div class="sanction-alert" style="margin-bottom:14px">
          <div class="sanction-title">⛔ {n_sanc_rep} fournisseur{'s' if n_sanc_rep>1 else ''} sanctionné{'s' if n_sanc_rep>1 else ''} détecté{'s' if n_sanc_rep>1 else ''} — Action légale immédiate requise</div>
          <div class="sanction-body">Ces fournisseurs apparaissent dans les bases de données OpenSanctions. Suspendre toute relation commerciale et consulter le service juridique.</div>
        </div>""",unsafe_allow_html=True)

    st.markdown(f"""<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0'>
      <div style='background:#0C1220;border:1px solid rgba(79,124,255,0.1);border-radius:9px;padding:13px;text-align:center'><div style='font-family:"Syne",sans-serif;font-size:1.75rem;font-weight:700;color:#7FA3FF'>{N}</div><div style='font-size:0.58rem;color:#202C44;text-transform:uppercase;letter-spacing:0.08em;margin-top:3px'>Total</div></div>
      <div style='background:#0C1220;border:1px solid rgba(0,212,140,0.15);border-radius:9px;padding:13px;text-align:center'><div style='font-family:"Syne",sans-serif;font-size:1.75rem;font-weight:700;color:#00D48C'>{n_v}</div><div style='font-size:0.58rem;color:#202C44;text-transform:uppercase;letter-spacing:0.08em;margin-top:3px'>Stables ({pv_}%)</div></div>
      <div style='background:#0C1220;border:1px solid rgba(255,140,46,0.15);border-radius:9px;padding:13px;text-align:center'><div style='font-family:"Syne",sans-serif;font-size:1.75rem;font-weight:700;color:#FF8C2E'>{n_o}</div><div style='font-size:0.58rem;color:#202C44;text-transform:uppercase;letter-spacing:0.08em;margin-top:3px'>Surveillance ({po__}%)</div></div>
      <div style='background:#0C1220;border:1px solid rgba(255,51,88,0.15);border-radius:9px;padding:13px;text-align:center'><div style='font-family:"Syne",sans-serif;font-size:1.75rem;font-weight:700;color:#FF3358'>{n_r}</div><div style='font-size:0.58rem;color:#202C44;text-transform:uppercase;letter-spacing:0.08em;margin-top:3px'>Critiques ({pr_}%)</div></div>
    </div>""",unsafe_allow_html=True)

    st.markdown("#### 02 — Alertes prioritaires")
    idc2="ID_Fournisseur" if "ID_Fournisseur" in res.columns else None
    top_r=res[res["Alerte"]=="🔴 Rouge"].nlargest(5,"Score")
    if len(top_r)>0:
        for _,row in top_r.iterrows():
            fd_=str(row[idc2]) if idc2 else f"#{row.name}"; se_=str(row.get("Secteur","N/A")); rg_=str(row.get("Region_Maroc","N/A")); sc_=row["Score"]; tf_=str(row.get("_topF","N/A"))
            sanc_ico="⛔ SANCTIONNÉ · " if intel_cache.get(str(row.get(idc2,row.name)),{}).get("sanctions",{}).get("sanctioned") else ""
            st.markdown(f"""<div style='background:rgba(255,51,88,0.04);border:1px solid rgba(255,51,88,0.18);border-radius:8px;padding:10px 14px;margin:4px 0;display:flex;align-items:center;gap:13px'>
              <div style='font-family:JetBrains Mono,monospace;font-size:1.35rem;font-weight:600;color:#FF3358;min-width:42px;text-align:center'>{sc_:.0f}</div>
              <div style='flex:1'><div style='font-size:0.82rem;font-weight:600;color:#EEF2FF'>{fd_}</div><div style='font-size:0.65rem;color:#445068;margin-top:2px'>{sanc_ico}{se_} · {rg_} · Facteur : {tf_}</div></div>
              <div style='font-size:0.58rem;color:#FF3358;font-weight:700;border:1px solid rgba(255,51,88,0.28);border-radius:20px;padding:3px 9px;white-space:nowrap'>ACTION IMMÉDIATE</div></div>""",unsafe_allow_html=True)
    else:
        st.markdown('<div class="ab ok"><div class="ab-i">✅</div><div><div class="ab-t">Aucune alerte critique</div></div></div>',unsafe_allow_html=True)

    if "Secteur" in res.columns:
        st.markdown("#### 03 — Analyse sectorielle")
        se_rpt=res.groupby("Secteur").agg(N=("Score","count"),Score_moy=("Score","mean"),Critiques=("Alerte",lambda x:(x=="🔴 Rouge").sum()),Stables=("Alerte",lambda x:(x=="🟢 Vert").sum())).round(1).reset_index()
        se_rpt["% Critique"]=(se_rpt["Critiques"]/se_rpt["N"]*100).round(0).astype(int)
        se_rpt["Statut"]=se_rpt["Score_moy"].apply(lambda s:"🔴 Critique" if s>p_so else "🟠 Vigilance" if s>p_sv else "🟢 Stable")
        st.dataframe(se_rpt.sort_values("Score_moy",ascending=False).rename(columns={"Score_moy":"Score moyen","Critiques":"🔴","Stables":"🟢"}),use_container_width=True,hide_index=True)

    st.markdown("#### 04 — Recommandations stratégiques")
    for ico,title,body,cls in [
        ("🔴",f"Actions immédiates — {n_r} fournisseurs","Réunions de crise, plans de contingence, identification d'alternatives. Priorité <b>2 semaines</b>.","cr"),
        ("⛔","Conformité sanctions",f"Vérifier <b>tous</b> les fournisseurs via OpenSanctions. {n_sanc_rep} signalement{'s' if n_sanc_rep>1 else ''} détecté{'s' if n_sanc_rep>1 else ''} — consulter le service juridique immédiatement.","cr" if n_sanc_rep>0 else "inf"),
        ("🟠",f"Surveillance renforcée — {n_o} fournisseurs","Reporting hebdomadaire, audits ce mois, plans de continuité.","wa"),
        ("🌐","Intelligence continue","Déployer la veille externe (OpenSanctions + World Bank + News) sur l'ensemble du portefeuille trimestriellement.","inf"),
        ("📊","Gouvernance","Mettre à jour le modèle trimestriellement. Intégrer des données macroéconomiques et financières.","inf"),
    ]:
        st.markdown(f'<div class="ab {cls}"><div class="ab-i">{ico}</div><div><div class="ab-t">{title}</div><div class="ab-b">{body}</div></div></div>',unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.62rem;color:#202C44;font-style:italic;background:#0C1220;border:1px solid #1B2540;border-radius:8px;padding:12px 16px;margin-top:14px;line-height:1.75'><b style='color:#445068'>Note méthodologique :</b> Les scores combinent apprentissage automatique non supervisé (Isolation Forest, VAE, HDBSCAN) et intelligence externe (OpenSanctions, World Bank APIs, veille médiatique). Chaque alerte doit être validée par les équipes métier et juridiques avant toute action. SupplyGuard Enterprise v4.0 · Université Mohammed V · FSJES Agdal · Master M.I.E.L · 2025–2026</div>",unsafe_allow_html=True)
    st.markdown("---")
    ex1,ex2,ex3=st.columns(3)
    with ex1:
        fc____=res.drop(columns=[c for c in res.columns if c.startswith("_")],errors="ignore").to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Rapport complet (CSV)",data=fc____,file_name=f"SupplyGuard_v4_{date.today().strftime('%Y%m%d')}.csv",mime="text/csv",use_container_width=True)
    with ex2:
        summ={"date":TODAY,"version":"4.0","analyste":uname,"role":role,"total":N,"score_moyen":round(smoy,1),"niveau":nlbl,"critiques":n_r,"surveillance":n_o,"stables":n_v,"sanctions_detectees":n_sanc_rep,"intel_enrichis":len(intel_cache)}
        st.download_button("⬇️ Synthèse JSON",data=json.dumps(summ,indent=2,ensure_ascii=False).encode("utf-8"),file_name=f"Synthese_v4_{date.today().strftime('%Y%m%d')}.json",mime="application/json",use_container_width=True)
    with ex3:
        r_____=res[res["Alerte"]=="🔴 Rouge"].drop(columns=[c for c in res.columns if c.startswith("_")],errors="ignore").to_csv(index=False).encode("utf-8-sig")
        st.download_button("🚨 Critiques (CSV)",data=r_____,file_name=f"Critiques_v4_{date.today().strftime('%Y%m%d')}.csv",mime="text/csv",use_container_width=True)

# ══════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════
st.markdown(f"""<div style='border-top:1px solid var(--b);margin-top:44px;padding:20px 0 8px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px'>
  <div style='display:flex;align-items:center;gap:9px'>
    <div style='width:22px;height:22px;border-radius:6px;background:linear-gradient(135deg,#4F7CFF,#1E3FCC);display:flex;align-items:center;justify-content:center;font-size:10px'>🛡️</div>
    <div><div style='font-size:0.75rem;font-weight:700;color:#EEF2FF;font-family:Syne,sans-serif'>SupplyGuard Enterprise</div>
    <div style='font-size:0.56rem;color:#202C44'>v4.0 · ML + APIs mondiales + Intelligence IA</div></div>
  </div>
  <div style='font-size:0.6rem;color:#202C44'>Université Mohammed V · FSJES Agdal · Master M.I.E.L · 2025–2026</div>
  <div style='font-size:0.6rem;color:#202C44'>Connecté : <b style='color:#445068'>{uname}</b> · {udisplay} · Session {rem//60}m{rem%60:02d}s</div>
</div>""", unsafe_allow_html=True)
