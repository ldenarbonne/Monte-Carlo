"""
Application Streamlit — Comparateur de méthodes de Monte-Carlo (réduction de variance)
Auteur : Laurent Motais de Narbonne
Lancement local : streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import mc_engine as eng

st.set_page_config(page_title="Monte-Carlo : réduction de variance", page_icon="🎲", layout="wide")

PALETTE = {
    "Plain (brute force)": "#4C5B6B",
    "Antithétique": "#E08A2E",
    "Variable de contrôle": "#2E8B57",
    "Importance sampling": "#C0392B",
    "Stratifié": "#7B5EA7",
    "Quasi-MC (Sobol)": "#8C5A3C",
    "Antithétique + CV": "#D16BA5",
}

# ------------------------------------------------------------------------------------------
# Barre latérale : paramètres
# ------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Paramètres")

    st.subheader("Marché (Black-Scholes)")
    S0 = st.number_input("Spot S₀", 1.0, 10_000.0, 100.0, step=5.0)
    r = st.number_input("Taux sans risque r", -0.05, 0.20, 0.03, step=0.005, format="%.3f")
    sigma = st.number_input("Volatilité σ", 0.01, 1.50, 0.20, step=0.01, format="%.2f")
    T = st.number_input("Maturité T (années)", 0.05, 30.0, 1.0, step=0.25)

    st.subheader("Produit")
    product_type = st.selectbox("Type", ["Call européen", "Call asiatique arithmétique"])
    K = st.number_input("Strike K", 1.0, 10_000.0, 100.0, step=5.0)
    n_steps = 12
    if product_type == "Call asiatique arithmétique":
        n_steps = st.slider("Nombre de dates de constatation", 2, 52, 12)

    st.subheader("Simulation")
    N = st.select_slider("Nombre de trajectoires N",
                         options=[1_000, 5_000, 10_000, 50_000, 100_000, 250_000, 500_000],
                         value=100_000, format_func=lambda x: f"{x:,}".replace(",", " "))
    seed = st.number_input("Graine aléatoire", 0, 10_000, 42)
    methods = st.multiselect("Méthodes comparées", list(eng.METHODS), default=list(eng.METHODS))
    if "Plain (brute force)" not in methods:
        methods = ["Plain (brute force)"] + methods
        st.caption("Le plain est toujours inclus : il sert de base au VRF.")

m = eng.Market(S0=S0, r=r, sigma=sigma, T=T)
prod = eng.EuropeanCall(K) if product_type == "Call européen" else eng.AsianArithCall(K, n_steps)


# ------------------------------------------------------------------------------------------
# Calculs (mis en cache)
# ------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def compute(mkt: tuple, ptype: str, K: float, n_steps: int, N: int, seed: int, methods: tuple):
    m = eng.Market(*mkt)
    p = eng.EuropeanCall(K) if ptype == "Call européen" else eng.AsianArithCall(K, n_steps)
    ref, src = eng.reference_price(p, m, n_ref=1_000_000)
    res = eng.run(p, m, N, seed, {k: eng.METHODS[k] for k in methods})
    base = res[0]
    rows = []
    for x in res:
        vrf = (base.stderr / x.stderr) ** 2 if x.stderr > 0 else np.nan
        rows.append({
            "Méthode": x.method, "Prix": x.price, "Erreur-type": x.stderr,
            "IC 95 % bas": x.price - 1.96 * x.stderr, "IC 95 % haut": x.price + 1.96 * x.stderr,
            "Écart à la réf.": x.price - ref, "Temps (ms)": 1000 * x.time,
            "VRF": vrf, "Efficacité": vrf * base.time / x.time,
        })
    return ref, src, pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compute_convergence(mkt: tuple, ptype: str, K: float, n_steps: int, seed: int, methods: tuple):
    m = eng.Market(*mkt)
    p = eng.EuropeanCall(K) if ptype == "Call européen" else eng.AsianArithCall(K, n_steps)
    Ns = [1_000, 4_000, 16_000, 64_000, 256_000]
    out = []
    for name in methods:
        for n in Ns:
            se = eng.run(p, m, n, seed, {name: eng.METHODS[name]})[0].stderr
            out.append({"Méthode": name, "N": n, "Erreur-type": se})
    return pd.DataFrame(out)


key = ((S0, r, sigma, T), product_type, K, n_steps)

# ------------------------------------------------------------------------------------------
# Mise en page
# ------------------------------------------------------------------------------------------
st.title("Monte-Carlo : comparaison des techniques de réduction de variance")
st.caption(f"{prod.name} · S₀ = {S0:g}, r = {r:.2%}, σ = {sigma:.0%}, T = {T:g} an(s) · "
           f"N = {N:,} trajectoires".replace(",", " "))

tab_cmp, tab_conv, tab_doc = st.tabs(["📊 Comparaison", "📉 Convergence", "📘 Méthodes"])

with tab_cmp:
    with st.spinner("Simulation en cours…"):
        ref, src, df = compute(*key, N, int(seed), tuple(methods))

    best = df.loc[df["VRF"].idxmax()]
    c1, c2, c3 = st.columns(3)
    c1.metric("Prix de référence", f"{ref:.4f}", help=src)
    c2.metric("Meilleur VRF", f"{best['VRF']:,.0f}".replace(",", " "), best["Méthode"], delta_color="off")
    c3.metric("Erreur-type plain", f"{df.iloc[0]['Erreur-type']:.2e}")
    st.caption(f"Référence : {src}.")

    st.dataframe(
        df.style.format({
            "Prix": "{:.4f}", "Erreur-type": "{:.2e}", "IC 95 % bas": "{:.4f}", "IC 95 % haut": "{:.4f}",
            "Écart à la réf.": "{:+.2e}", "Temps (ms)": "{:.1f}", "VRF": "{:,.1f}", "Efficacité": "{:,.1f}",
        }).background_gradient(subset=["VRF"], cmap="Greens"),
        hide_index=True, width="stretch",
    )

    g1, g2 = st.columns(2)
    with g1:
        fig = go.Figure()
        for _, row in df.iterrows():
            fig.add_trace(go.Scatter(
                x=[row["Prix"]], y=[row["Méthode"]], mode="markers",
                marker=dict(size=9, color=PALETTE.get(row["Méthode"])),
                error_x=dict(type="data", array=[1.96 * row["Erreur-type"]], thickness=2, width=6),
                showlegend=False, hovertemplate="%{y}<br>Prix %{x:.4f}<extra></extra>"))
        fig.add_vline(x=ref, line_dash="dot", line_color="black", annotation_text="Référence")
        fig.update_layout(title="Prix estimé et IC à 95 %", height=380, margin=dict(l=10, r=10, t=50, b=10),
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig = go.Figure(go.Bar(
            x=df["VRF"], y=df["Méthode"], orientation="h",
            marker_color=[PALETTE.get(x) for x in df["Méthode"]],
            text=[f"{v:,.1f}".replace(",", " ") for v in df["VRF"]], textposition="outside"))
        fig.update_layout(title="Facteur de réduction de variance (échelle log)", height=380,
                          xaxis_type="log", margin=dict(l=10, r=10, t=50, b=10),
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")

    st.download_button("Télécharger les résultats (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "mc_results.csv", "text/csv")

with tab_conv:
    st.write("Erreur-type en fonction de N (log-log). La pente −1/2 caractérise le Monte-Carlo "
             "standard : les méthodes de réduction de variance décalent la droite vers le bas, "
             "tandis que la stratification et le quasi-Monte-Carlo peuvent accélérer la pente.")
    if st.button("Lancer l'étude de convergence", type="primary"):
        with st.spinner("Calcul de la convergence (5 tailles d'échantillon par méthode)…"):
            cv = compute_convergence(*key, int(seed), tuple(methods))
        fig = go.Figure()
        for name, g in cv.groupby("Méthode", sort=False):
            fig.add_trace(go.Scatter(x=g["N"], y=g["Erreur-type"], mode="lines+markers", name=name,
                                     line=dict(color=PALETTE.get(name), width=2)))
        p0 = cv[cv["Méthode"] == "Plain (brute force)"].iloc[0]
        Ns = np.array(sorted(cv["N"].unique()), float)
        fig.add_trace(go.Scatter(x=Ns, y=p0["Erreur-type"] * np.sqrt(p0["N"] / Ns), mode="lines",
                                 name="Pente N^-1/2", line=dict(color="black", dash="dot", width=1)))
        fig.update_layout(xaxis_type="log", yaxis_type="log", height=520,
                          xaxis_title="Nombre de trajectoires N", yaxis_title="Erreur-type",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

with tab_doc:
    st.markdown("### Principe commun")
    st.latex(r"\hat V_N=\frac{1}{N}\sum_{i=1}^{N} e^{-rT}\,f\big(S^{(i)}\big),\qquad "
             r"\text{err.-type}=\frac{\sigma_f}{\sqrt N}")
    st.markdown("Réduire l'erreur d'un facteur 10 en brute force coûte 100 fois plus de trajectoires. "
                "Chaque technique agit soit sur **σ_f** (variance de l'estimateur), soit sur la "
                "**vitesse de convergence**.")
    st.markdown("""
| Méthode | Idée | Cas favorable |
|---|---|---|
| **Antithétique** | Paires (Z, −Z) négativement corrélées | Payoff monotone en Z |
| **Variable de contrôle** | Y − β(X − E[X]) avec E[X] connu | Contrôle très corrélé (asiatique géométrique) |
| **Importance sampling** | Changement de loi Z → Z + θ, pondéré par la vraisemblance | Événements rares (options très OTM, queues de distribution) |
| **Stratifié** | Partition de W_T en strates équiprobables + pont brownien | Payoff dépendant surtout de S_T |
| **Quasi-MC (Sobol)** | Suites à discrépance faible, brouillées | Dimension effective faible ; convergence proche de 1/N |
""")
    st.latex(r"\beta^*=\frac{\operatorname{Cov}(Y,X)}{\operatorname{Var}(X)},\qquad "
             r"\operatorname{Var}(Y_{cv})=(1-\rho_{XY}^2)\operatorname{Var}(Y)")
    st.latex(r"\mathbb E_P[f(Z)]=\mathbb E_Q\!\left[f(Z)\,e^{-\theta^\top Z+\frac12\|\theta\|^2}\right],"
             r"\quad Z\sim\mathcal N(\theta,I)\text{ sous }Q")
    st.markdown("**Indicateurs.** VRF = Var(plain) / Var(méthode) à N égal ; "
                "efficacité = VRF × temps(plain) / temps(méthode).")
    st.markdown("**Références.** P. Glasserman, *Monte Carlo Methods in Financial Engineering*, "
                "Springer, 2003 (ch. 4-5) · A. Kemna & A. Vorst, *Journal of Banking & Finance*, 1990.")
