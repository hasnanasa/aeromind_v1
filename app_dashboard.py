import streamlit as st
import requests
import pandas as pd
import time
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================
API_URL = "http://localhost:8000"

st.set_page_config(page_title="AEROMIND-MRO", page_icon="✈️", layout="wide")

st.title("✈️ AEROMIND-MRO : Centre de Contrôle de Maintenance")
st.caption(f"🔗 Connecté à l'API : {API_URL} | {datetime.now().strftime('%H:%M:%S')}")

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.header("⚙️ Paramètres")
auto_refresh = st.sidebar.checkbox("🔄 Auto-refresh (3s)", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Contraintes Logistiques")
hangar = st.sidebar.slider("Hangar disponible (Jours)", 0, 15, 3)
part = st.sidebar.slider("Pièce disponible (Jours)", 0, 15, 4)
law = st.sidebar.slider("Deadline FAA (Jours)", 1, 30, 10)

# ==========================================
# FLEET STATUS
# ==========================================
st.subheader("🛩️ État de la Flotte")

try:
    r = requests.get(f"{API_URL}/api/fleet/status", timeout=3)
    if r.status_code == 200:
        fleet = r.json()["fleet"]
        
        if not fleet:
            st.info("⏳ En attente de données ACARS... Lancez `python simulate_acars.py`")
        else:
            # Affichage en colonnes
            cols = st.columns(len(fleet))
            for i, ac in enumerate(fleet):
                with cols[i]:
                    color = "🔴" if ac["alert_level"] == "CRITICAL" else ("🟠" if ac["alert_level"] == "WARNING" else "🟢")
                    st.metric(
                        label=f"{color} {ac['aircraft_tail']}",
                        value=f"RUL: {ac['rul']:.0f}h",
                        delta=ac["phase"]
                    )
    else:
        st.error("❌ Erreur API")
except Exception as e:
    st.error(f"❌ Impossible de contacter l'API. Avez-vous lancé `python main_api.py` ?\n\n{e}")

# ==========================================
# DIAGNOSTIC
# ==========================================
st.markdown("---")
st.subheader("🔬 Diagnostic Multi-Agent")

col1, col2 = st.columns([1, 2])

with col1:
    try:
        r = requests.get(f"{API_URL}/api/fleet/status", timeout=3)
        fleet_list = [f["aircraft_tail"] for f in r.json()["fleet"]] if r.status_code == 200 else []
    except:
        fleet_list = []
    
    selected = st.selectbox("Sélectionner l'avion", fleet_list if fleet_list else ["F-A01"])
    
    if st.button("🚀 Lancer le Diagnostic", type="primary"):
        with st.spinner("Analyse Neo4j + RAG + OR-Tools..."):
            try:
                r = requests.post(f"{API_URL}/api/diagnose", json={
                    "aircraft_tail": selected,
                    "hangar_available_day": hangar,
                    "part_arrival_day": part,
                    "legal_deadline": law
                }, timeout=30)
                
                if r.status_code == 200:
                    data = r.json()
                    st.session_state["last_report"] = data
                    if data["status"] == "APPROVED":
                        st.success("✅ Maintenance autorisée par la FAA")
                    elif data["status"] == "CRISIS_MODE":
                        st.warning("⚠️ Plan de crise activé")
                    else:
                        st.error("❌ Maintenance rejetée")
                else:
                    st.error(f"Erreur : {r.text}")
            except Exception as e:
                st.error(f"Erreur : {e}")

with col2:
    if "last_report" in st.session_state:
        st.text_area("Rapport de Maintenance", st.session_state["last_report"]["report"], height=400)
    else:
        st.info("Sélectionnez un avion et lancez le diagnostic pour voir le rapport.")

# ==========================================
# HISTORIQUE
# ==========================================
st.markdown("---")
st.subheader(f"📈 Historique RUL - {selected}")

try:
    r = requests.get(f"{API_URL}/api/aircraft/{selected}/history?limit=30", timeout=3)
    if r.status_code == 200:
        history = r.json()["history"]
        if history:
            df = pd.DataFrame(history)
            df["index"] = range(len(df))
            st.line_chart(df.set_index("index")["rul"], height=250)
        else:
            st.info("Pas encore d'historique pour cet avion.")
except Exception:
    pass

# ==========================================
# AUTO-REFRESH
# ==========================================
if auto_refresh:
    time.sleep(3)
    st.rerun()