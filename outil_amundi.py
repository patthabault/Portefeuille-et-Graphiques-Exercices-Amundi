import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# L'objectif du code est de créer un portfeuille optimal qui maximise un score globale
# Le code permet egalement de créer des graphiques à partir du fichier excel 

st.set_page_config(page_title="Optimisation de Portefeuille", layout="wide")
st.title("Optimisation de Portefeuille Multi-Critères")

# Chargement du fichier
uploaded_file = st.file_uploader("Téléverser le fichier Excel d'analyse des données", type=["xlsx"])
if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
else:
    st.stop()

# Nettoyage du fichier

df.replace(["#N/A Field Not Applicable"], np.nan, inplace=True)
df = df.apply(pd.to_numeric, errors='ignore')
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)

#Exemple de filtre sur les actions
df = df[df['ESG Score'] >= 0.5].copy()


# Calcul du score fondamental
#Chaque score est normalise entre 0 et 1 pour que tous les parametres du score aient la meme echelle
def calculer_score_fondamental(i):
    action = df.iloc[i]
    
    pe = float(action['BEst P/E Ratio'])
    ltg = float(action['BEst LTG EPS'])
    pe5 = float(action['Price / Earnings - 5 Year Average'])
    
    score =0

    # Score PEG (plus petit = meilleur)
    peg = pe / ltg if ltg > 0 else 0
    peg_min = (df['BEst P/E Ratio'] / df['BEst LTG EPS'].replace(0, np.nan)).min()
    peg_max = (df['BEst P/E Ratio'] / df['BEst LTG EPS'].replace(0, np.nan)).max()
    score += np.clip((peg_max - peg) / (peg_max - peg_min + 1e-9), 0, 1)
    

    # Score PE/PE5 (plus petit = meilleur)
    ratio = pe / pe5 if pe5 > 0 else 0
    ratio_min = (df['BEst P/E Ratio'] / df['Price / Earnings - 5 Year Average'].replace(0, np.nan)).min()
    ratio_max = (df['BEst P/E Ratio'] / df['Price / Earnings - 5 Year Average'].replace(0, np.nan)).max()
    score += np.clip((ratio_max - ratio) / (ratio_max - ratio_min + 1e-9), 0, 1)
    

    # Score LTG (plus grand = meilleur)
    ltg_min = df['BEst LTG EPS'].min()
    ltg_max = df['BEst LTG EPS'].max()
    score += np.clip((ltg - ltg_min) / (ltg_max - ltg_min + 1e-9), 0, 1)
    

    return score / 3

    
# Calcul du score ESG pour chaque action
# On normalise le score Esg entre 0 et 1
def calculer_score_esg_seul(i):
    esg = float(df.iloc[i]['ESG Score'])
    esg_min = df['ESG Score'].min()
    esg_max = df['ESG Score'].max()
    return np.clip((esg - esg_min) / (esg_max - esg_min + 1e-9), 0, 1)


# Calcul d'une matrice de covariance qui combine la volatilité individuelle et les corrélations sectorielles/pays
def construire_covariance():
    n = len(df)
    s1 = df['Sector (1)'].astype('category').cat.codes.to_numpy()
    s2 = df['Sector (2)'].astype('category').cat.codes.to_numpy()
    c  = df['Risk Country'].astype('category').cat.codes.to_numpy()
    
    # Calcul de la volatilité moyenne pour chaque action (combinaison de volatilité historique et implicite)
    volatilites = (0.7 * df['Volatility 360 Day Calc'].values + \
                   0.3 * df['12 Month Put Implied Volatility'].values) / 100
    
    # Matrice de corrélation basée sur les secteurs et pays
    corr = np.ones((n, n)) * 0.1
    corr += (s1[:, None] == s1[None, :]) * 0.9
    corr += (s2[:, None] == s2[None, :]) * 0.8
    corr += (c[:, None]  == c[None, :]) * 0.7
    corr = np.minimum(corr / 2.5, 1.0)
    
    # Conversion en matrice de covariance en intégrant les volatilités individuelles
    cov_matrix = corr * np.outer(volatilites, volatilites)
    
    return cov_matrix

# calcul du score total
def markowitz_score_total(nb_portfolios, w1, w2, w3, w4):
    n_actions = len(df)
    cov_matrix = construire_covariance()

    # pour le rendement et la volatilite attendu, on combine les valeurs historiques et les perspectives de marche 
    rendements = 0.3 * df['Upside with Target Price from Analyst'].values + \
                 0.7 * df['1 Year Total Return - Previous'].values / 100
    

    scores_fundamental = np.array([calculer_score_fondamental(i) for i in range(n_actions)])
    scores_esg = np.array([calculer_score_esg_seul(i) for i in range(n_actions)])
    
    #Verification que tous les seteurs (1) sont présent
    secteurs_uniques = df['Sector (1)'].dropna().unique()
    secteur_index = {secteur: np.where(df['Sector (1)'] == secteur)[0] for secteur in secteurs_uniques}
    def verifier_secteurs(p):
        for indices in secteur_index.values():
            if np.sum(p[indices]) <= 0.001:
                return False
        return True

    # Simulation de portfeuilles avec des poids aleatoires
    np.random.seed(42)
    poids_all = np.random.random((nb_portfolios, n_actions))
    poids_all /= poids_all.sum(axis=1, keepdims=True)
    poids_valides = np.array([p for p in poids_all if verifier_secteurs(p)])

    if len(poids_valides) == 0:
        return None, None, None, None, None
    
    # Calcul des parametres pour les portefeuilles
    rendement = poids_valides @ rendements
    esg = poids_valides @ scores_esg
    fund = poids_valides @ scores_fundamental
    
    # Calcul du risque avec la matrice de covariance qui inclut la volatilité
    risque = np.sqrt(np.einsum('ij,jk,ik->i', poids_valides, cov_matrix, poids_valides))

    # Normalisation du risque et des rendments entre 0 et 1 pour avoir la meme echelle que les score esg et fondamentaux
    def norm(x): return (x - x.min()) / (x.max() - x.min() + 1e-9)
    rendement_n = norm(rendement)
    inv_risque = norm(1 / (risque + 1e-9))
    esg_n = norm(esg)
    fund_n = norm(fund)
     
    # Calcul des scores globaux
    score_total = w1 * rendement_n + w2 * inv_risque + w3 * esg_n + w4 * fund_n
    idx_opt = np.argmax(score_total)

    return rendement, risque, score_total, poids_valides[idx_opt], idx_opt

# Creation des onglets streamlit
tab1, tab2 = st.tabs(["Analyse des Données", "Optimisation du Portefeuille"])

# Onglet 1 qui comporte les graphiques
with tab1:
    st.header("Analyse visuelle des données")

    # Risk / Return moyen par secteur
    risk_return_sector = df.groupby("Sector (1)").agg({
        "Volatility 360 Day Calc": "mean",
        "1 Year Total Return - Previous": "mean"
    }).reset_index()

    fig1 = px.scatter(
        risk_return_sector,
        x="Volatility 360 Day Calc",
        y="1 Year Total Return - Previous",
        color="Sector (1)",
        size_max=15,
        title="Risk / Return moyen par secteur"
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Rendement vs Volatilité
    fig2 = px.scatter(
        df,
        x="Volatility 360 Day Calc",
        y="1 Year Total Return - Previous",
        color="Sector (1)",
        size="BEst P/E Ratio",
        hover_data=["Price / Earnings - 5 Year Average"],
        title="Rendement vs Volatilité (taille = P/E)"
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Distribution rendement et volatilité
    fig3 = px.box(
        df,
        x="Sector (1)",
        y="1 Year Total Return - Previous",
        title="Distribution du rendement par secteur"
    )
    st.plotly_chart(fig3, use_container_width=True)

    fig4 = px.box(
        df,
        x="Sector (1)",
        y="Volatility 360 Day Calc",
        title="Distribution de la volatilité par secteur"
    )
    st.plotly_chart(fig4, use_container_width=True)

    # Matrice de corrélation
    num_cols = df.select_dtypes(include='number')
    corr = num_cols.corr()
    fig5 = px.imshow(
        corr,
        text_auto=True,
        title="Matrice de corrélation"
    )
    st.plotly_chart(fig5, use_container_width=True)

    # ESG vs Performance
    fig6 = px.scatter(
        df,
        x="ESG Score",
        y="1 Year Total Return - Previous",
        trendline="ols",
        title="ESG Score vs Performance"
    )
    st.plotly_chart(fig6, use_container_width=True)

    # Upside moyen par secteur
    upside_sector = df.groupby("Sector (1)")["Upside with Target Price from Analyst"].mean().sort_values()
    fig7 = px.bar(
        upside_sector,
        orientation="h",
        title="Upside moyen par secteur (selon analystes)"
    )
    st.plotly_chart(fig7, use_container_width=True)

    # Volatilité Réelle vs Implicite
    fig8 = px.scatter(
        df,
        x="Volatility 360 Day Calc",
        y="12 Month Put Implied Volatility",
        color="Sector (1)",
        title="Volatilité Réelle vs Implicite"
    )
    fig8.add_trace(go.Scatter(
        x=[df["Volatility 360 Day Calc"].min(), df["Volatility 360 Day Calc"].max()],
        y=[df["Volatility 360 Day Calc"].min(), df["Volatility 360 Day Calc"].max()],
        mode='lines',
        line=dict(color='black', dash='dash'),
        name='Parité Implicite/Réelle'
    ))
    st.plotly_chart(fig8, use_container_width=True)


with tab2:
    st.header("Optimisation du portefeuille")
    col1, col2 = st.columns(2)
    with col1:
        w1 = st.slider("Poids du rendement (w1)", 0.0, 1.0, 0.4, 0.05)
        w2 = st.slider("Poids de 1/volatilité (w2)", 0.0, 1.0, 0.2, 0.05)
    with col2:
        w3 = st.slider("Poids du score ESG (w3)", 0.0, 1.0, 0.2, 0.05)
        w4 = st.slider("Poids du score fondamental (w4)", 0.0, 1.0, 0.2, 0.05)

    # Vérifier que la somme des poids = 1
    if (w1 + w2 + w3 + w4) != 1.0:
        st.warning("La somme des poids doit être égale à 1.")
        st.stop()

    nb_portfolios = st.number_input("Nombre de portefeuilles simulés", min_value=1000, max_value=50000,
                                    value=10000, step=1000)

    if st.button("Lancer l'optimisation"):
        with st.spinner("Optimisation en cours..."):
            rendement, risque, score_total, poids_opt, idx_opt = markowitz_score_total(nb_portfolios, w1, w2, w3, w4)

        if idx_opt is None:
            st.warning("Aucun portefeuille optimal trouvé.")
        else:
            fig_opt = go.Figure()
            fig_opt.add_trace(go.Scatter(
                x=risque, y=rendement, mode='markers',
                marker=dict(color=score_total, colorscale='RdYlGn', showscale=True, size=6),
                name='Portefeuilles simulés'
            ))
            fig_opt.add_trace(go.Scatter(
                x=[risque[idx_opt]], y=[rendement[idx_opt]],
                mode='markers+text',
                marker=dict(color='red', size=12, line=dict(color='black', width=2)),
                text=["Portefeuille Optimal"], textposition="top center",
                name='Portefeuille Optimal'
            ))
            fig_opt.update_layout(title="Portefeuilles simulés",
                                  xaxis_title="Risque (Écart-type)", yaxis_title="Rendement")
            st.plotly_chart(fig_opt, use_container_width=True)

            st.subheader("Composition du portefeuille optimal")
            df_opt = df.copy()
            df_opt["Poids"] = poids_opt
            df_opt = df_opt[df_opt["Poids"] > 0.01].sort_values("Poids", ascending=False)
            df_opt["Poids (%)"] = df_opt["Poids"] * 100
            st.dataframe(df_opt[[df_opt.columns[0], "Sector (1)", "Poids (%)",
                                 "1 Year Total Return - Previous", "Volatility 360 Day Calc", "ESG Score"]])
