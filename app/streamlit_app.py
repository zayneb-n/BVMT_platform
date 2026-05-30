import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sqlalchemy import create_engine, text
from pathlib import Path

# Module utilitaire prévisions
from ./notebooks/predictions import (
    charger_modele,
    entreprises_disponibles,
    generer_previsions,
    metriques_prevision,
)

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).parent.parent
DB_PATH    = BASE_DIR / "notebooks" / "data" / "dw_finance.db"
MODELS_DIR = BASE_DIR / "models"

# ---------------------------------------------------------------------------
# Configuration Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BVMT Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS — palette navy / DM Sans
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0a1628;
    border-right: 1px solid #1e3a5f;
}
[data-testid="stSidebar"] * { color: #e8edf5 !important; }

/* Métriques */
[data-testid="stMetric"] {
    background: #0d2137;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 12px 16px;
}

/* Titres */
h1 { color: #4fc3f7 !important; font-weight: 700 !important; }
h2 { color: #e8edf5 !important; font-weight: 600 !important; }
h3 { color: #90caf9 !important; font-weight: 500 !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cache — engine + données
# ---------------------------------------------------------------------------
@st.cache_resource
def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}")

@st.cache_data
def load_kpis() -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM kpis", get_engine())

@st.cache_data
def load_faits() -> pd.DataFrame:
    return pd.read_sql("""
        SELECT f.valeur, f.id_temps, f.id_entreprise,
               e.entreprise, e.secteur, e.ticker,
               t.annee, p.poste_std, p.categorie, et.etat
        FROM faits f
        JOIN dim_entreprise e ON f.id_entreprise = e.id_entreprise
        JOIN dim_temps      t ON f.id_temps      = t.id_temps
        JOIN dim_poste      p ON f.id_poste      = p.id_poste
        JOIN dim_etat      et ON f.id_etat       = et.id_etat
    """, get_engine())

# ---------------------------------------------------------------------------
# Palette couleurs entreprises
# ---------------------------------------------------------------------------
PALETTE = {
    "AIR_LIQUIDE": "#4fc3f7",
    "ALKIMIA":     "#81d4fa",
    "ASSAD":       "#f48fb1",
    "SAH":         "#a5d6a7",
    "SIAME":       "#ffcc80",
    "SOMOCER":     "#ce93d8",
    "SOTUVER":     "#80cbc4",
    "STIP":        "#ef9a9a",
}

PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="#061020",
    plot_bgcolor="#061020",
    font_family="DM Sans",
)

# ===========================================================================
# PAGE 1 — Vue d'ensemble
# ===========================================================================
def page_vue_ensemble(df_kpis: pd.DataFrame, df_faits: pd.DataFrame):
    st.title("Vue d'ensemble — Performance Globale")

    annees = sorted(df_kpis["annee"].unique())
    annee_sel = st.select_slider("Année", options=annees, value=annees[-1])

    df = df_kpis[df_kpis["annee"] == annee_sel]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Entreprises analysées", len(df["entreprise"].unique()))
    col2.metric("CA moyen (MDT)", f"{df['CA'].mean():,.0f}" if "CA" in df else "N/A")
    col3.metric("ROE moyen (%)", f"{df['ROE'].mean():.1f}" if "ROE" in df else "N/A")
    col4.metric("Marge nette moy. (%)", f"{df['Marge_nette'].mean():.1f}" if "Marge_nette" in df else "N/A")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    # CA par entreprise
    if "CA" in df.columns:
        with col_a:
            fig = px.bar(
                df.sort_values("CA", ascending=True),
                x="CA", y="entreprise", orientation="h",
                title=f"Chiffre d'Affaires {annee_sel}",
                color="entreprise",
                color_discrete_map=PALETTE,
                **PLOTLY_THEME
            )
            st.plotly_chart(fig, use_container_width=True)

    # Scatter CA vs Marge nette
    if "CA" in df.columns and "Marge_nette" in df.columns:
        with col_b:
            fig2 = px.scatter(
                df, x="CA", y="Marge_nette",
                text="entreprise", size_max=30,
                color="entreprise", color_discrete_map=PALETTE,
                title=f"CA vs Marge Nette {annee_sel}",
                labels={"CA": "CA (MDT)", "Marge_nette": "Marge nette (%)"},
                **PLOTLY_THEME
            )
            fig2.update_traces(textposition="top center")
            st.plotly_chart(fig2, use_container_width=True)

    # Évolution CA sur la période
    if "CA" in df_kpis.columns:
        fig3 = px.line(
            df_kpis, x="annee", y="CA",
            color="entreprise", color_discrete_map=PALETTE,
            markers=True, title="Évolution du CA 2015–2024",
            **PLOTLY_THEME
        )
        st.plotly_chart(fig3, use_container_width=True)


# ===========================================================================
# PAGE 2 — Rentabilité
# ===========================================================================
def page_rentabilite(df_kpis: pd.DataFrame):
    st.title("Rentabilité")

    entreprises = sorted(df_kpis["entreprise"].unique())
    sel = st.multiselect("Entreprises", entreprises, default=entreprises)
    df = df_kpis[df_kpis["entreprise"].isin(sel)]

    col1, col2 = st.columns(2)

    kpis_rent = [k for k in ["ROE", "ROA", "Marge_nette", "Marge_exploitation", "Marge_brute"] if k in df.columns]

    with col1:
        if "ROE" in df.columns:
            fig = px.line(df, x="annee", y="ROE", color="entreprise",
                          color_discrete_map=PALETTE, markers=True,
                          title="ROE — Rentabilité des Capitaux Propres (%)",
                          **PLOTLY_THEME)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "ROA" in df.columns:
            fig2 = px.line(df, x="annee", y="ROA", color="entreprise",
                           color_discrete_map=PALETTE, markers=True,
                           title="ROA — Rentabilité des Actifs (%)",
                           **PLOTLY_THEME)
            st.plotly_chart(fig2, use_container_width=True)

    # Heatmap marges
    if kpis_rent:
        annee_max = df["annee"].max()
        df_heat = df[df["annee"] == annee_max].set_index("entreprise")[kpis_rent]
        fig3 = px.imshow(
            df_heat.round(1), text_auto=True,
            color_continuous_scale="Blues",
            title=f"Heatmap Rentabilité — {annee_max}",
            **PLOTLY_THEME
        )
        st.plotly_chart(fig3, use_container_width=True)


# ===========================================================================
# PAGE 3 — Liquidité & Solvabilité
# ===========================================================================
def page_liquidite(df_kpis: pd.DataFrame):
    st.title("Liquidité & Solvabilité")

    annees = sorted(df_kpis["annee"].unique())
    annee_sel = st.select_slider("Année", options=annees, value=annees[-1], key="liq_annee")
    df = df_kpis[df_kpis["annee"] == annee_sel]

    col1, col2, col3 = st.columns(3)

    for col, kpi, label, seuil in [
        (col1, "Liquidite_generale",  "Liquidité Générale",   1.0),
        (col2, "Liquidite_reduite",   "Liquidité Réduite",    0.8),
        (col3, "Liquidite_immediate", "Liquidité Immédiate",  0.2),
    ]:
        if kpi in df.columns:
            with col:
                fig = px.bar(
                    df.sort_values(kpi, ascending=True),
                    x=kpi, y="entreprise", orientation="h",
                    color="entreprise", color_discrete_map=PALETTE,
                    title=f"{label} — {annee_sel}",
                    **PLOTLY_THEME
                )
                fig.add_vline(x=seuil, line_dash="dash", line_color="#f48fb1",
                              annotation_text=f"Seuil {seuil}")
                st.plotly_chart(fig, use_container_width=True)

    # Heatmap endettement
    kpis_end = [k for k in ["Ratio_endettement", "Autonomie_financiere", "Effet_levier"] if k in df_kpis.columns]
    if kpis_end:
        st.subheader("Heatmap Endettement")
        df_heat = df.set_index("entreprise")[kpis_end]
        fig4 = px.imshow(df_heat.round(2), text_auto=True,
                         color_continuous_scale="RdYlGn_r",
                         title=f"Endettement — {annee_sel}",
                         **PLOTLY_THEME)
        st.plotly_chart(fig4, use_container_width=True)


# ===========================================================================
# PAGE 4 — Équilibre Financier
# ===========================================================================
def page_equilibre(df_kpis: pd.DataFrame):
    st.title("Équilibre Financier")

    kpis_eq = [k for k in ["FR", "BFR", "TN"] if k in df_kpis.columns]
    if not kpis_eq:
        st.warning("Colonnes FR/BFR/TN non trouvées dans la table kpis.")
        return

    entreprises = sorted(df_kpis["entreprise"].unique())
    sel = st.multiselect("Entreprises", entreprises, default=entreprises[:4], key="eq_sel")
    df = df_kpis[df_kpis["entreprise"].isin(sel)]

    for kpi in kpis_eq:
        fig = px.bar(
            df, x="annee", y=kpi, color="entreprise",
            barmode="group", color_discrete_map=PALETTE,
            title=f"{kpi} par entreprise (2015–2024)",
            **PLOTLY_THEME
        )
        fig.add_hline(y=0, line_dash="dash", line_color="#ffffff", opacity=0.4)
        st.plotly_chart(fig, use_container_width=True)

    # Structure bilan
    kpis_struct = [k for k in ["Poids_actif_immob", "Poids_actif_courant", "Poids_stocks"] if k in df_kpis.columns]
    if kpis_struct:
        annee_max = df["annee"].max()
        df_s = df_kpis[df_kpis["annee"] == annee_max]
        fig2 = px.bar(df_s, x="entreprise", y=kpis_struct,
                      barmode="stack", title=f"Structure du Bilan — {annee_max}",
                      **PLOTLY_THEME)
        st.plotly_chart(fig2, use_container_width=True)


# ===========================================================================
# PAGE 5 — SIG Complets
# ===========================================================================
def page_sig(df_kpis: pd.DataFrame):
    st.title("SIG — Soldes Intermédiaires de Gestion")

    entreprise = st.selectbox("Entreprise", sorted(df_kpis["entreprise"].unique()), key="sig_ent")
    df = df_kpis[df_kpis["entreprise"] == entreprise]

    sig_cols = [k for k in ["VA", "EBE", "RE", "RF", "RC", "RN"] if k in df.columns]

    if sig_cols:
        # Cascade SIG
        fig = go.Figure()
        for kpi in sig_cols:
            fig.add_trace(go.Scatter(
                x=df["annee"], y=df[kpi], mode="lines+markers",
                name=kpi, line=dict(width=2)
            ))
        fig.update_layout(title=f"Cascade SIG — {entreprise}",
                          xaxis_title="Année", yaxis_title="MDT",
                          **PLOTLY_THEME)
        st.plotly_chart(fig, use_container_width=True)

    # Treemap VA par secteur
    if "VA" in df_kpis.columns and "secteur" in df_kpis.columns:
        annee_max = df_kpis["annee"].max()
        df_tm = df_kpis[df_kpis["annee"] == annee_max].dropna(subset=["VA"])
        fig2 = px.treemap(
            df_tm, path=["secteur", "entreprise"], values="VA",
            title=f"Valeur Ajoutée par Secteur — {annee_max}",
            color="VA", color_continuous_scale="Blues",
            **PLOTLY_THEME
        )
        st.plotly_chart(fig2, use_container_width=True)


# ===========================================================================
# PAGE 6 — Croissance & Flux
# ===========================================================================
def page_croissance(df_kpis: pd.DataFrame):
    st.title("Croissance & Flux de Trésorerie")

    col1, col2 = st.columns(2)

    # Taux de croissance CA
    kpis_crois = [k for k in ["Croissance_CA", "Croissance_RN", "Croissance_VA"] if k in df_kpis.columns]
    if kpis_crois and "Croissance_CA" in df_kpis.columns:
        with col1:
            fig = px.line(df_kpis, x="annee", y="Croissance_CA",
                          color="entreprise", color_discrete_map=PALETTE,
                          markers=True, title="Taux de Croissance CA (%)",
                          **PLOTLY_THEME)
            fig.add_hline(y=0, line_dash="dash", line_color="#f48fb1", opacity=0.6)
            st.plotly_chart(fig, use_container_width=True)

    # Flux exploitation
    if "Flux_exploitation" in df_kpis.columns:
        with col2:
            fig2 = px.bar(df_kpis, x="annee", y="Flux_exploitation",
                          color="entreprise", barmode="group",
                          color_discrete_map=PALETTE,
                          title="Flux d'Exploitation (MDT)",
                          **PLOTLY_THEME)
            st.plotly_chart(fig2, use_container_width=True)

    # Ratio flux / résultat net
    if "Ratio_flux_RN" in df_kpis.columns:
        fig3 = px.line(df_kpis, x="annee", y="Ratio_flux_RN",
                       color="entreprise", color_discrete_map=PALETTE,
                       markers=True, title="Ratio Flux Exploitation / Résultat Net",
                       **PLOTLY_THEME)
        st.plotly_chart(fig3, use_container_width=True)


# ===========================================================================
# PAGE 7 — Focus Entreprise
# ===========================================================================
def page_focus(df_kpis: pd.DataFrame):
    st.title("Focus Entreprise")

    entreprise = st.selectbox("Sélectionner une entreprise",
                               sorted(df_kpis["entreprise"].unique()), key="focus_ent")
    df = df_kpis[df_kpis["entreprise"] == entreprise]

    # Métriques dernière année
    derniere = df[df["annee"] == df["annee"].max()].iloc[0]
    cols = st.columns(4)
    for i, (kpi, label) in enumerate([
        ("ROE",           "ROE (%)"),
        ("ROA",           "ROA (%)"),
        ("Marge_nette",   "Marge nette (%)"),
        ("Liquidite_generale", "Liquidité générale"),
    ]):
        if kpi in derniere:
            cols[i].metric(label, f"{derniere[kpi]:.2f}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    rent_cols = [k for k in ["ROE", "ROA", "Marge_nette"] if k in df.columns]
    if rent_cols:
        with col1:
            fig = px.line(df.melt(id_vars="annee", value_vars=rent_cols),
                          x="annee", y="value", color="variable",
                          title=f"Rentabilité — {entreprise}",
                          **PLOTLY_THEME)
            st.plotly_chart(fig, use_container_width=True)

    eq_cols = [k for k in ["FR", "BFR", "TN"] if k in df.columns]
    if eq_cols:
        with col2:
            fig2 = px.bar(df.melt(id_vars="annee", value_vars=eq_cols),
                          x="annee", y="value", color="variable",
                          barmode="group",
                          title=f"Équilibre Financier — {entreprise}",
                          **PLOTLY_THEME)
            fig2.add_hline(y=0, line_dash="dash", line_color="#ffffff", opacity=0.3)
            st.plotly_chart(fig2, use_container_width=True)

    # Tableau complet KPIs
    with st.expander("Voir tous les KPIs"):
        st.dataframe(df.set_index("annee").T, use_container_width=True)


# ===========================================================================
# PAGE 8 — Architecture DW
# ===========================================================================
def page_architecture_dw():
    st.title("Architecture du Data Warehouse & Gouvernance")
    st.subheader("Modèle Conceptuel en Étoile (SQLite)")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        L'application repose sur un **Data Warehouse relationnel local (`dw_finance.db`)** alimenté par un pipeline ETL 
        qui extrait les données brutes de `BASE_FINALE.xlsx`, applique les règles de gestion (exclusion de SITEX, filtres 2015-2024), 
        puis charge les données selon un modèle en étoile optimisé pour les requêtes analytiques.
        """)
    with col2:
        st.success("● Base de données connectée (SQLite)")
        st.metric(label="Période Analysée", value="2015 - 2024")

    st.info("Schéma Conceptuel des Tables chargées en Base")

    tab_faits, tab_kpis, tab_dims = st.tabs(["Table de Faits", "Table Agrégée (KPIs)", "Tables de Dimensions"])

    with tab_faits:
        st.code("""
TABLE : faits
├── id_fait (PK)
├── id_entreprise (FK -> dim_entreprise)
├── id_poste      (FK -> dim_poste)
├── id_temps      (FK -> dim_temps)
├── id_etat       (FK -> dim_etat)
└── valeur (FLOAT)
        """, language="text")

    with tab_kpis:
        st.markdown("**Cette table pré-calculée par l'ETL regroupe les indicateurs de performance clés :**")
        st.code("""
TABLE : kpis (Agrégée)
├── Dimensions  : entreprise, annee
├── Liquidité   : Liquidité générale, Liquidité réduite, Liquidité immédiate
├── Rentabilité : ROE (%), ROA (%), Marge nette (%)
├── Endettement : Endettement total, Autonomie financière, Solvabilité globale
└── SIG Bruts   : VA, EBE, RE, RF, RC, RN
        """, language="text")

    with tab_dims:
        st.code("""
TABLES DE DIMENSIONS :
├── dim_entreprise : id_entreprise (PK), entreprise, secteur, cote_bvmt, marche, ticker, pays
├── dim_temps      : id_temps (PK), annee, label_annee
├── dim_poste      : id_poste (PK), poste, poste_std, categorie
└── dim_etat       : id_etat (PK), etat
        """, language="text")

    try:
        df_preview = pd.read_sql("SELECT * FROM kpis LIMIT 5", get_engine())
        st.subheader("Aperçu des 5 premières lignes — Table kpis")
        st.dataframe(df_preview, use_container_width=True)
    except Exception:
        st.warning("Assurez-vous que 'dw_finance.db' est généré dans le répertoire data/.")


# ===========================================================================
# PAGE 9 — Requêtes SQL
# ===========================================================================
def page_sql():
    st.title("Requêtes SQL — Interface Libre")

    requetes_exemple = {
        "Top ROE par entreprise (dernière année)":
            "SELECT entreprise, annee, ROE FROM kpis WHERE annee = (SELECT MAX(annee) FROM kpis) ORDER BY ROE DESC",
        "Évolution CA — SIAME":
            "SELECT annee, CA FROM kpis WHERE entreprise = 'SIAME' ORDER BY annee",
        "FR/BFR/TN toutes entreprises 2023":
            "SELECT entreprise, FR, BFR, TN FROM kpis WHERE annee = 2023 ORDER BY entreprise",
    }

    choix = st.selectbox("Exemples de requêtes", ["(personnalisée)"] + list(requetes_exemple.keys()))
    default_sql = requetes_exemple.get(choix, "SELECT * FROM kpis LIMIT 10")
    sql = st.text_area("Requête SQL", value=default_sql, height=120)

    if st.button("Exécuter"):
        try:
            df_res = pd.read_sql(sql, get_engine())
            st.success(f"{len(df_res)} lignes retournées")
            st.dataframe(df_res, use_container_width=True)
            csv = df_res.to_csv(index=False).encode("utf-8")
            st.download_button("Télécharger CSV", csv, "resultat_sql.csv", "text/csv")
        except Exception as e:
            st.error(f"Erreur SQL : {e}")


# ===========================================================================
# PAGE 10 — Prévisions ML (ARIMA)
# ===========================================================================
def page_previsions():
    st.title("Prévisions Boursières — Modèles ARIMA")

    # Entreprises disponibles (fichiers .pkl présents)
    dispo = entreprises_disponibles(MODELS_DIR)

    if not dispo:
        st.error(
            f"Aucun fichier `.pkl` trouvé dans `{MODELS_DIR}`.\n\n"
            "Veuillez exécuter le notebook 03 dans Colab, télécharger les `.pkl` "
            "et les déposer dans le dossier `models/`."
        )
        return

    col_sel, col_horizon = st.columns([2, 1])
    with col_sel:
        entreprise = st.selectbox("Entreprise", dispo, key="prev_ent")
    with col_horizon:
        horizon = st.slider("Horizon (jours ouvrables)", min_value=5, max_value=60,
                            value=20, step=5, key="prev_horizon")

    if st.button("Générer la prévision", type="primary"):
        with st.spinner(f"Chargement du modèle ARIMA — {entreprise}..."):
            model = charger_modele(entreprise, MODELS_DIR)

        if model is None:
            st.error(f"Modèle introuvable pour {entreprise}.")
            return

        with st.spinner("Calcul des prévisions..."):
            df_prev = generer_previsions(model, horizon)

        # ── Métriques ──────────────────────────────────────────────────────
        # Dernier cours connu : première valeur prévue comme proxy si pas de données réelles
        dernier_cours = df_prev["prevision"].iloc[0]
        metriques = metriques_prevision(df_prev, dernier_cours)

        c1, c2, c3 = st.columns(3)
        c1.metric("Prévision J+1", f"{metriques['j1']} DT")
        c2.metric(f"Prévision J+{horizon}", f"{metriques['j_horizon']} DT")
        c3.metric(
            "Variation estimée",
            f"{metriques['variation_pct']:+.2f} %",
            delta=f"{metriques['variation_pct']:+.2f} %"
        )

        # ── Graphique Plotly ────────────────────────────────────────────────
        fig = go.Figure()

        # Intervalle de confiance 95%
        fig.add_trace(go.Scatter(
            x=pd.concat([df_prev["date"], df_prev["date"][::-1]]),
            y=pd.concat([df_prev["upper_95"], df_prev["lower_95"][::-1]]),
            fill="toself",
            fillcolor="rgba(79, 195, 247, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="IC 95%",
        ))

        # Prévision pointillée
        fig.add_trace(go.Scatter(
            x=df_prev["date"], y=df_prev["prevision"],
            mode="lines+markers",
            line=dict(color="#4fc3f7", width=2, dash="dot"),
            marker=dict(size=5),
            name="Prévision ARIMA",
        ))

        fig.update_layout(
            title=f"Prévision ARIMA — {entreprise} — Horizon {horizon}j",
            xaxis_title="Date",
            yaxis_title="Cours (DT)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            **PLOTLY_THEME
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Tableau des prévisions ──────────────────────────────────────────
        with st.expander("Voir le tableau des prévisions journalières"):
            df_display = df_prev.copy()
            df_display["date"] = df_display["date"].dt.strftime("%d/%m/%Y")
            df_display.columns = ["Date", "Prévision (DT)", "Borne inf. 95%", "Borne sup. 95%"]
            st.dataframe(df_display, use_container_width=True)
            csv = df_display.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Télécharger les prévisions CSV",
                csv,
                f"previsions_{entreprise}_{horizon}j.csv",
                "text/csv"
            )


# ===========================================================================
# NAVIGATION SIDEBAR
# ===========================================================================
PAGES = {
    "Vue d'ensemble":          page_vue_ensemble,
    "Rentabilité":             page_rentabilite,
    "Liquidité & Solvabilité": page_liquidite,
    "Équilibre Financier":     page_equilibre,
    "SIG Complets":            page_sig,
    "Croissance & Flux":       page_croissance,
    "Focus Entreprise":        page_focus,
    "Architecture DW":         page_architecture_dw,
    "Requêtes SQL":            page_sql,
    "Prévisions ML":           page_previsions,
}

def main():
    with st.sidebar:
        st.markdown("## BVMT Platform")
        st.markdown("*M1 Business Analytics 2025-2026*")
        st.markdown("---")
        page_sel = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.markdown("---")
        st.caption("Data Warehouse : SQLite\nModèles : ARIMA (pmdarima)")

    # Chargement données (sauf pages sans besoin de DB)
    pages_sans_db = {"Architecture DW", "Prévisions ML"}

    if page_sel in pages_sans_db:
        if page_sel == "Architecture DW":
            PAGES[page_sel]()
        else:
            PAGES[page_sel]()
    else:
        try:
            df_kpis = load_kpis()
            df_faits = load_faits()
        except Exception as e:
            st.error(f"Connexion base de données impossible : {e}\nVérifiez que `dw_finance.db` est bien dans `notebooks/data/`.")
            return

        fn = PAGES[page_sel]
        import inspect
        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        if len(params) == 2:
            fn(df_kpis, df_faits)
        elif len(params) == 1:
            fn(df_kpis)
        else:
            fn()


if __name__ == "__main__":
    main()