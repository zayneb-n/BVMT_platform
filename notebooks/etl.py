import os
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
from sqlalchemy import create_engine

def run_etl():
    print("Demarrage du pipeline ETL de la plateforme BVMT...")
    
    # =========================================================================
    # CONFIGURATION CONFIGURATION DYNAMIQUE DES CHEMINS (PATHLIB)
    # =========================================================================
    # BASE_DIR pointe automatiquement vers la racine de votre projet (BVMT-PLATFORM)
    BASE_DIR = Path(__file__).resolve().parent
    DATA_DIR = BASE_DIR / "data"
    
    # Configuration des chemins cibles dans le dossier "data"
    file_path = DATA_DIR / "BASE_FINALE.xlsx"
    db_path = DATA_DIR / "dw_finance.db"
    
    # S'assurer que le dossier "data" existe physiquement
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Vérification de l'existence du fichier d'entrée
    if not file_path.exists():
        print(f"Erreur : Fichier source '{file_path}' introuvable.")
        print("Veuillez vous assurer que 'BASE_FINALE.xlsx' est place dans le dossier 'data'.")
        return False

    print(f"Lecture du fichier Excel source : {file_path}")
    df_brut = pd.read_excel(file_path, engine='openpyxl')
    df = df_brut.copy()

    # =========================================================================
    # 1. NETTOYAGE, TRAITEMENTS ET FILTRES DES DONNEES
    # =========================================================================
    print("Nettoyage et filtrage de l'historique financier...")
    ENTREPRISES_EXCLUES = ["SITEX"]  # Radiée de la cote BVMT
    ANNEE_MIN, ANNEE_MAX = 2015, 2024

    # Exclusion des entreprises non suivies
    df = df[~df["entreprise"].isin(ENTREPRISES_EXCLUES)]

    # Cast et nettoyage rigoureux des formats numériques
    df["annee"]  = pd.to_numeric(df["annee"], errors="coerce").astype("Int64")
    df["valeur"] = (df["valeur"].astype(str).str.strip()
                    .str.replace(" ", "", regex=False)
                    .str.replace(",", ".", regex=False))
    df["valeur"] = pd.to_numeric(df["valeur"], errors="coerce")

    # Normalisation des chaînes de caractères
    for col in ["entreprise", "etat", "poste", "poste_std"]:
        df[col] = df[col].astype(str).str.strip()

    # Élimination des lignes invalides et des doublons d'intégrité
    df = df.dropna(subset=["valeur", "annee"])
    df = df.drop_duplicates(subset=["entreprise", "poste_std", "annee"])

    # Application du filtre temporel inclusif
    df = df[df["annee"].between(ANNEE_MIN, ANNEE_MAX)]

    # =========================================================================
    # 2. CONFIGURATION DES DICTIONNAIRES DE REFERENCE (METADONNEES)
    # =========================================================================
    ENTREPRISE_INFO = {
        'AIR_LIQUIDE': ('Industrie / Chimie', True, 'Marche Principal', 'AL'),
        'ALKIMIA': ('Industrie / Chimie', True, 'Marche Principal', 'ALKM'),
        'ASSAD': ('Industrie / Automobile', True, 'Marche Principal', 'ASSAD'),
        'SAH': ('Biens de Consommation / Hygiene', True, 'Marche Principal', 'SAH'),
        'SIAME': ('Industrie / Electrique', True, 'Marche Principal', 'SIAME'),
        'SOMOCER': ('Industrie / Materiaux', True, 'Marche Principal', 'SMC'),
        'SOTUVER': ('Industrie / Emballage', True, 'Marche Principal', 'STUVR'),
        'STIP': ('Industrie / Pneumatiques', True, 'Marche Principal', 'STIP')
    }

    CATEGORIE_MAP = {
        "CA total":"Revenus", "CA local":"Revenus", "CA export":"Revenus",
        "Ventes STEG":"Revenus", "Total produits exploit":"Revenus",
        "Autres gains ordinaires":"Revenus", "Produits financiers":"Revenus",
        "Produits des placements":"Revenus", "Produits des placements et financiers":"Revenus",
        "Produits des participations":"Revenus", "Quote-part subventions inscrites en resultat":"Revenus",
        "RRR":"Revenus", "RRR accordes":"Revenus", "Reprises provisions":"Revenus",
        "Cout des ventes":"Charges", "Charges personnel":"Charges",
        "Frais distribution":"Charges", "Frais administration":"Charges",
        "DAP":"Charges", "Amortissements et provisions":"Charges",
        "Amort corporels":"Charges", "Amort incorporels":"Charges",
        "Achats consumes matieres et emballages":"Charges",
        "Achats matieres et approvisionnements consumes":"Charges",
        "Autres charges exploit":"Charges", "Total charges exploit":"Charges",
        "Charges financieres nettes":"Charges", "Contribution sociale":"Charges",
        "Contribution sociale / autres taxes":"Charges", "Impot sur les benefices":"Charges",
        "Impot sur les societes":"Charges", "Elements exceptionnels":"Charges",
        "Elements extraordinaires":"Charges", "Resultat net":"Resultats",
        "Stocks":"Actifs Courants", "Stocks (brut)":"Actifs Courants", "Creances clients":"Actifs Courants",
        "Clients et comptes rattaches (brut)":"Actifs Courants", "Liquidites et equivalents de liquidites":"Actifs Courants",
        "Placements financiers":"Actifs Courants", "Autres actifs courants":"Actifs Courants",
        "Total Actif Courant":"Actifs Courants", "ACTIFS COURANTS":"Actifs Courants",
        "Immo corporelles":"Actifs Non Courants", "Immobilisations financieres":"Actifs Non Courants",
        "Total Actif Non Courant":"Actifs Non Courants", "Total actifs immobilises":"Actifs Non Courants",
        "ACTIFS NON COURANTS":"Actifs Non Courants", "Total Actif":"Actifs Non Courants",
        "Capital social":"Capitaux Propres", "Capitaux propres":"Capitaux Propres",
        "CAPITAUX PROPRES":"Capitaux Propres", "TOTAL CAPITAUX PROPRES":"Capitaux Propres",
        "Dettes financieres LT":"Passifs Non Courants", "Total Passif Non Courant":"Passifs Non Courants",
        "PASSIFS NON COURANTS":"Passifs Non Courants", "Concours bancaires":"Passifs Courants",
        "Fournisseurs et comptes rattaches":"Passifs Courants", "Autres passifs courants":"Passifs Courants",
        "Total Passif Courant":"Passifs Courants", "PASSIFS COURANTS":"Passifs Courants"
    }

    # =========================================================================
    # 3. CONSTRUCTION DES DIMENSIONS ET DE LA TABLE DE FAITS (MODELE EN ETOILE)
    # =========================================================================
    print("Construction des dimensions du modele en etoile...")
    
    # DIM_Entreprise
    dim_entreprise = df[["entreprise"]].drop_duplicates().reset_index(drop=True)
    dim_entreprise["id_entreprise"] = range(1, len(dim_entreprise)+1)
    dim_entreprise["secteur"]    = dim_entreprise["entreprise"].map(lambda x: ENTREPRISE_INFO.get(x,("Autre",False,"N/A","N/A"))[0])
    dim_entreprise["cote_bvmt"]  = dim_entreprise["entreprise"].map(lambda x: ENTREPRISE_INFO.get(x,("Autre",False,"N/A","N/A"))[1])
    dim_entreprise["marche"]     = dim_entreprise["entreprise"].map(lambda x: ENTREPRISE_INFO.get(x,("Autre",False,"N/A","N/A"))[2])
    dim_entreprise["ticker"]     = dim_entreprise["entreprise"].map(lambda x: ENTREPRISE_INFO.get(x,("Autre",False,"N/A","N/A"))[3])
    dim_entreprise["pays"]       = "Tunisie"
    dim_entreprise = dim_entreprise[["id_entreprise","entreprise","secteur","cote_bvmt","marche","ticker","pays"]]

    # DIM_Temps
    dim_temps = df[["annee"]].drop_duplicates().sort_values("annee").reset_index(drop=True)
    dim_temps["id_temps"] = range(1, len(dim_temps)+1)
    dim_temps["annee"]    = dim_temps["annee"].astype(int)
    dim_temps["label_annee"] = dim_temps["annee"].astype(str)
    dim_temps = dim_temps[["id_temps","annee","label_annee"]]

    # DIM_Poste
    dim_poste = df[["poste","poste_std"]].drop_duplicates().reset_index(drop=True)
    dim_poste["id_poste"]  = range(1, len(dim_poste)+1)
    dim_poste["categorie"] = dim_poste["poste_std"].map(CATEGORIE_MAP).fillna("Autre")
    dim_poste = dim_poste[["id_poste","poste","poste_std","categorie"]]

    # DIM_Etat
    dim_etat = df[["etat"]].drop_duplicates().reset_index(drop=True)
    dim_etat["id_etat"] = range(1, len(dim_etat)+1)
    dim_etat = dim_etat[["id_etat","etat"]]

    # TABLE DE FAITS
    print("Alignement des cles etrangeres et table des faits...")
    faits = df.merge(dim_entreprise[["id_entreprise","entreprise"]], on="entreprise")
    faits = faits.merge(dim_poste[["id_poste","poste","poste_std"]], on=["poste","poste_std"])
    faits = faits.merge(dim_etat[["id_etat","etat"]], on="etat")
    faits = faits.merge(dim_temps[["id_temps","annee"]], on="annee")
    
    faits["id_fait"] = range(1, len(faits)+1)
    faits = faits[["id_fait", "id_entreprise", "id_poste", "id_etat", "id_temps", "valeur"]]

    # =========================================================================
    # 4. ENGINE DE PIVOT ET CALCULS DE RATIOS (TABLE KPIS FLATTENED)
    # =========================================================================
    print("Traitement analytique des indicateurs & Ratios de Synthese...")
    df_analyse = (
        faits.merge(dim_entreprise,on="id_entreprise").merge(dim_temps,on="id_temps")
             .merge(dim_poste,on="id_poste").merge(dim_etat,on="id_etat")
    )
    df_pivot = (
        df_analyse.groupby(["entreprise","annee","poste_std"])["valeur"]
        .first().unstack("poste_std").reset_index()
    )

    def get(col):
        if col in df_pivot.columns: return df_pivot[col].fillna(0)
        return pd.Series(0.0, index=df_pivot.index)

    # Extraction des agrégats du Bilan
    actif_courant    = get("Total Actif Courant")
    passif_courant   = get("Total Passif Courant")
    stocks           = get("Stocks").where(get("Stocks")>0, get("Stocks (brut)")).fillna(0)
    tresorerie       = get("Liquidites et equivalents de liquidites")
    capitaux_propres = get("Capitaux propres").replace(0,np.nan).fillna(get("CAPITAUX PROPRES")).fillna(0)
    total_actif      = get("Total Actif")
    total_passif     = get("Total Passif").replace(0,np.nan).fillna(get("TOTAL CP + PASSIFS")).fillna(0)
    actif_nc         = get("Total Actif Non Courant").replace(0,np.nan).fillna(get("ACTIFS NON COURANTS")).fillna(0)
    dettes_lt        = get("Dettes financieres LT")
    creances         = get("Creances clients").replace(0,np.nan).fillna(get("Clients et comptes rattaches (brut)")).fillna(0)

    # Extraction du Compte de Résultat
    ca               = get("CA total")
    cout_ventes      = get("Cout des ventes").abs()
    resultat_net     = get("RESULTAT NET DE L'EXERCICE").replace(0,np.nan).fillna(get("Resultat net")).fillna(get("Resultat de l'exercice")).fillna(0)
    resultat_exploit = get("RESULTAT D'EXPLOITATION")
    produits_fin     = get("Produits financiers").replace(0,np.nan).fillna(get("Produits des placements et financiers")).fillna(0)
    charges_fin      = get("Charges financieres nettes").abs()

    # Variables SIG & Éléments annexes
    charges_personnel = get("Charges personnel").abs()
    contribution_soc  = get("Contribution sociale").replace(0,np.nan).fillna(get("Contribution sociale / autres taxes")).abs().fillna(0)
    dap               = get("DAP").abs()
    amort_prov        = get("Amortissements et provisions").abs()
    reprises          = get("Reprises provisions")
    autres_produits   = get("Autres produits d'exploitation")
    autres_charges    = get("Autres charges exploit").abs()
    impot             = get("Impot sur les societes").abs() + get("Impot sur les benefices").abs()
    elements_extra    = get("Elements extraordinaires") + get("Elements exceptionnels")
    subventions       = get("Quote-part subventions inscrites en resultat")
    variation_stocks  = get("Variation stocks") + get("Variation des stocks")
    consommations     = get("Achats matieres et approvisionnements consumes").abs() + get("Achats consumes matieres et emballages").abs()
    flux_exploit      = get("FLUX DE TRESORERIE EXPLOITATION").replace(0,np.nan).fillna(get("FLUX LIES A L'EXPLOITATION")).fillna(get("Flux de tresorerie provenant de l'exploitation")).fillna(0)

    kpi = df_pivot[["entreprise","annee"]].copy()

    # 4.1 LIQUIDITÉ
    kpi["Liquidite generale"]  = actif_courant / passif_courant.replace(0,np.nan)
    kpi["Liquidite reduite"]   = (actif_courant - stocks) / passif_courant.replace(0,np.nan)
    kpi["Liquidite immediate"] = tresorerie / passif_courant.replace(0,np.nan)

    # 4.2 RENTABILITÉ
    kpi["Rent. capitaux propres (%)"] = (resultat_net / capitaux_propres.replace(0,np.nan)) * 100
    kpi["Rent. actifs (%)"]           = (resultat_net / total_actif.replace(0,np.nan)) * 100
    kpi["Marge nette (%)"]            = (resultat_net / ca.replace(0,np.nan)) * 100
    kpi["Marge exploitation (%)"]     = (resultat_exploit / ca.replace(0,np.nan)) * 100
    kpi["Marge brute (%)"]            = ((ca - cout_ventes) / ca.replace(0,np.nan)) * 100

    # 4.3 ENDETTEMENT ET STRUCTURE
    kpi["Endettement total"]       = total_passif / total_actif.replace(0,np.nan)
    kpi["Autonomie financiere"]    = capitaux_propres / total_actif.replace(0,np.nan)
    kpi["Effet de levier"]         = total_passif / capitaux_propres.replace(0,np.nan)
    kpi["Ratio dettes LT / CP"]    = dettes_lt / capitaux_propres.replace(0,np.nan)
    kpi["Couverture charges fin."] = resultat_exploit / produits_fin.replace(0,np.nan)
    kpi["Solvabilite globale"]     = total_actif / total_passif.replace(0,np.nan)

    # 4.4 ACTIVITÉ
    kpi["Rotation actifs"]       = ca / total_actif.replace(0,np.nan)
    kpi["Delai clients (jours)"] = (creances / ca.replace(0,np.nan)) * 360
    kpi["Rotation stocks"]       = cout_ventes / stocks.replace(0,np.nan)

    # 4.5 ÉQUILIBRE FINANCIER
    kpi["Fonds de roulement (FR)"] = (capitaux_propres + dettes_lt) - actif_nc
    kpi["Besoin en FR (BFR)"]      = actif_courant - passif_courant
    kpi["Tresorerie nette"]        = kpi["Fonds de roulement (FR)"] - kpi["Besoin en FR (BFR)"]

    # 4.6 STRUCTURE DU BILAN (%)
    kpi["Actif immob - Total actif (%)"]   = (actif_nc / total_actif.replace(0,np.nan)) * 100
    kpi["Actif courant - Total actif (%)"] = (actif_courant / total_actif.replace(0,np.nan)) * 100
    kpi["Stocks - Total actif (%)"]        = (stocks / total_actif.replace(0,np.nan)) * 100
    kpi["Creances - Total actif (%)"]      = (creances / total_actif.replace(0,np.nan)) * 100

    # 4.7 SOLDES INTERMÉDIAIRES DE GESTION (SIG)
    kpi["SIG - Marge commerciale"]       = ca - cout_ventes - variation_stocks
    kpi["SIG - Production exercice"]     = ca
    kpi["SIG - Valeur Ajoutee"]          = kpi["SIG - Marge commerciale"] + kpi["SIG - Production exercice"] + subventions - consommations
    kpi["SIG - EBE"]                     = kpi["SIG - Valeur Ajoutee"] - contribution_soc - charges_personnel
    dotations = dap + amort_prov
    kpi["SIG - Resultat exploitation"]   = kpi["SIG - EBE"] - dotations + reprises + autres_produits - autres_charges
    kpi["SIG - Resultat financier"]      = produits_fin - charges_fin
    kpi["SIG - Resultat courant av. IS"] = kpi["SIG - Resultat exploitation"] + kpi["SIG - Resultat financier"]
    kpi["SIG - Resultat net"]            = kpi["SIG - Resultat courant av. IS"] + elements_extra - impot

    # 4.8 METRIQUES DE CROISSANCE ANNUELLE
    kpi = kpi.sort_values(["entreprise","annee"])
    kpi["Croissance CA (%)"]           = kpi.groupby("entreprise")["SIG - Production exercice"].transform(lambda s: s.pct_change()*100)
    kpi["Croissance Resultat net (%)"] = kpi.groupby("entreprise")["SIG - Resultat net"].transform(lambda s: s.pct_change()*100)
    kpi["Croissance VA (%)"]           = kpi.groupby("entreprise")["SIG - Valeur Ajoutee"].transform(lambda s: s.pct_change()*100)

    # 4.9 FLUX ET PERSISTENCE TRÉSORERIE
    kpi["Flux tresorerie exploitation"] = flux_exploit
    kpi["Flux / Resultat net"]          = flux_exploit / resultat_net.replace(0,np.nan)

    # Enrichissement avec les métadonnées de l'entreprise
    kpi = kpi.merge(dim_entreprise[["entreprise","secteur","cote_bvmt","marche","ticker"]], on="entreprise", how="left")

    # =========================================================================
    # 5. CHARGEMENT (LOAD) DANS LE DATA WAREHOUSE SQLITE
    # =========================================================================
    print(f"Sauvegarde relationnelle dans SQLite DB ({db_path})...")
    engine = create_engine(f"sqlite:///{str(db_path)}")
    
    tables_to_load = {
        "dim_entreprise": dim_entreprise,
        "dim_temps": dim_temps,
        "dim_poste": dim_poste,
        "dim_etat": dim_etat,
        "faits": faits,
        "kpis": kpi
    }

    for table_name, dataframe in tables_to_load.items():
        dataframe.to_sql(table_name, engine, if_exists="replace", index=False)
        print(f"   Table '{table_name}' injectee -> {len(dataframe):,} lignes")

    print(f"\nPipeline ETL execute avec succes ! Le fichier '{db_path}' est synchronise pour Streamlit.")
    return True

if __name__ == "__main__":
    run_etl()