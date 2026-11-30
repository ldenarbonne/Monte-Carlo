"""
mc_engine.py — Moteur de Monte-Carlo comparant les techniques de réduction de variance
=====================================================================================

Modèle      : Black-Scholes (mouvement brownien géométrique), taux r et volatilité sigma constants.
Produits    : - Call européen (formule fermée disponible -> référence exacte)
              - Call européen très en dehors de la monnaie (cas d'école pour l'importance sampling)
              - Call asiatique arithmétique à monitoring discret (pas de formule fermée)
Estimateurs : 1. Plain / brute force
              2. Variables antithétiques
              3. Variable de contrôle (S_T pour l'européen, asiatique géométrique pour l'asiatique)
              4. Importance sampling (translation de la moyenne des gaussiennes, shift calibré sur pilote)
              5. Échantillonnage stratifié (stratification de W_T + pont brownien conditionnel)
              6. Quasi-Monte-Carlo (Sobol brouillé, erreur estimée sur réplications indépendantes)
              7. Combiné : antithétique + variable de contrôle

Métriques   : prix, erreur-type, IC à 95 %, erreur vs référence, temps, facteur de réduction
              de variance (VRF) et efficacité = VRF x (temps plain / temps méthode).

Références  : P. Glasserman, *Monte Carlo Methods in Financial Engineering*, Springer, 2003 (ch. 4) ;
              A. Kemna & A. Vorst (1990), « A pricing method for options based on average asset
              values », J. of Banking & Finance — variable de contrôle géométrique pour l'asiatique.

Usage       : python mc_engine.py                 # comparaison N = 100 000 + étude de convergence
              python mc_engine.py --N 400000 --seed 7 --no-plot
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import norm, qmc


# ----------------------------------------------------------------------------------------------
# Marché et produits
# ----------------------------------------------------------------------------------------------
@dataclass
class Market:
    S0: float = 100.0
    r: float = 0.03
    sigma: float = 0.20
    T: float = 1.0

    @property
    def disc(self) -> float:
        return np.exp(-self.r * self.T)


def bs_call(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


class Product:
    """Interface : n_steps, payoff(S), control(S), control_mean (actualisée), reference()."""
    name: str
    n_steps: int

    def payoff(self, S: np.ndarray) -> np.ndarray: ...
    def control(self, S: np.ndarray) -> np.ndarray: ...
    def control_mean(self, m: Market) -> float: ...
    def reference(self, m: Market) -> float | None: ...


@dataclass
class EuropeanCall(Product):
    K: float
    label: str = "Call européen"

    n_steps: int = 1

    @property
    def name(self):
        return f"{self.label} K={self.K:g}"

    def payoff(self, S):
        return np.maximum(S[:, -1] - self.K, 0.0)

    def control(self, S):           # contrôle : S_T, E[e^{-rT} S_T] = S0
        return S[:, -1]

    def control_mean(self, m):
        return m.S0

    def reference(self, m):
        return bs_call(m.S0, self.K, m.r, m.sigma, m.T)


@dataclass
class AsianArithCall(Product):
    K: float
    n_steps: int = 12

    @property
    def name(self):
        return f"Asiatique arithm. K={self.K:g}, {self.n_steps} dates"

    def payoff(self, S):
        return np.maximum(S.mean(axis=1) - self.K, 0.0)

    def control(self, S):           # contrôle : call asiatique géométrique (formule fermée)
        G = np.exp(np.log(S).mean(axis=1))
        return np.maximum(G - self.K, 0.0)

    def control_mean(self, m):
        n, T = self.n_steps, m.T
        mu = np.log(m.S0) + (m.r - 0.5 * m.sigma**2) * T * (n + 1) / (2 * n)
        v = m.sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
        d1 = (mu - np.log(self.K) + v) / np.sqrt(v)
        d2 = d1 - np.sqrt(v)
        return m.disc * (np.exp(mu + 0.5 * v) * norm.cdf(d1) - self.K * norm.cdf(d2))

    def reference(self, m):
        return None                 # calculée numériquement (voir reference_price)


# ----------------------------------------------------------------------------------------------
# Génération des trajectoires
# ----------------------------------------------------------------------------------------------
def paths_from_Z(Z: np.ndarray, m: Market) -> np.ndarray:
    """Z : (N, d) incréments gaussiens N(0,1) -> S : (N, d) aux dates T/d, 2T/d, ..., T."""
    d = Z.shape[1]
    dt = m.T / d
    logS = np.log(m.S0) + np.cumsum((m.r - 0.5 * m.sigma**2) * dt + m.sigma * np.sqrt(dt) * Z, axis=1)
    return np.exp(logS)


def disc_payoff(Z, prod, m):
    return m.disc * prod.payoff(paths_from_Z(Z, m))


@dataclass
class Result:
    method: str
    price: float
    stderr: float
    time: float
    n_paths: int


# ----------------------------------------------------------------------------------------------
# Estimateurs
# ----------------------------------------------------------------------------------------------
def mc_plain(prod, m, N, rng):
    Y = disc_payoff(rng.standard_normal((N, prod.n_steps)), prod, m)
    return Y.mean(), Y.std(ddof=1) / np.sqrt(N)


def mc_antithetic(prod, m, N, rng):
    Z = rng.standard_normal((N // 2, prod.n_steps))
    Y = 0.5 * (disc_payoff(Z, prod, m) + disc_payoff(-Z, prod, m))   # moyennes de paires (i.i.d.)
    return Y.mean(), Y.std(ddof=1) / np.sqrt(len(Y))


def _cv(Y, X, EX):
    """Variable de contrôle à beta optimal estimé sur l'échantillon (biais en O(1/N), négligeable)."""
    C = np.cov(Y, X)
    beta = C[0, 1] / C[1, 1]
    return Y - beta * (X - EX)


def mc_control_variate(prod, m, N, rng):
    S = paths_from_Z(rng.standard_normal((N, prod.n_steps)), m)
    Y = m.disc * prod.payoff(S)
    X = m.disc * prod.control(S)
    Ycv = _cv(Y, X, prod.control_mean(m))
    return Ycv.mean(), Ycv.std(ddof=1) / np.sqrt(N)


def mc_antithetic_cv(prod, m, N, rng):
    Z = rng.standard_normal((N // 2, prod.n_steps))
    S1, S2 = paths_from_Z(Z, m), paths_from_Z(-Z, m)
    Y = 0.5 * m.disc * (prod.payoff(S1) + prod.payoff(S2))
    X = 0.5 * m.disc * (prod.control(S1) + prod.control(S2))
    Ycv = _cv(Y, X, prod.control_mean(m))
    return Ycv.mean(), Ycv.std(ddof=1) / np.sqrt(len(Ycv))


def _is_weighted(Z, c, prod, m):
    """Échantillonnage sous N(theta, I) avec theta_i = c/sqrt(d) ; rapport de vraisemblance dP/dQ."""
    d = prod.n_steps
    theta = c / np.sqrt(d)
    Zs = Z + theta
    LR = np.exp(-theta * Zs.sum(axis=1) + 0.5 * c**2)
    return disc_payoff(Zs, prod, m) * LR


def mc_importance_sampling(prod, m, N, rng, pilot=4000, grid=np.linspace(0.0, 4.0, 41)):
    # 1) calibrage du shift c minimisant le second moment estimé sur un pilote (coût inclus dans le temps)
    Zp = rng.standard_normal((pilot, prod.n_steps))
    second_moment = [np.mean(_is_weighted(Zp, c, prod, m) ** 2) for c in grid]
    c_star = grid[int(np.argmin(second_moment))]
    # 2) estimation principale
    Y = _is_weighted(rng.standard_normal((N, prod.n_steps)), c_star, prod, m)
    return Y.mean(), Y.std(ddof=1) / np.sqrt(N)


def mc_stratified(prod, m, N, rng, per_stratum=10):
    """Stratification de W_T en M strates équiprobables (allocation proportionnelle),
    trajectoire complétée par pont brownien conditionnel à W_T."""
    d = prod.n_steps
    M = max(N // per_stratum, 2)
    n_j = N // M
    U = (np.repeat(np.arange(M), n_j) + rng.random(M * n_j)) / M
    ZT = norm.ppf(U)                                   # gaussienne terminale stratifiée
    if d == 1:
        Z = ZT[:, None]
    else:
        dt = m.T / d
        t = np.arange(1, d + 1) * dt
        W = np.cumsum(np.sqrt(dt) * rng.standard_normal((M * n_j, d)), axis=1)
        W += (t / m.T) * (np.sqrt(m.T) * ZT[:, None] - W[:, [-1]])  # conditionnement sur W_T
        Z = np.diff(np.hstack([np.zeros((len(W), 1)), W]), axis=1) / np.sqrt(dt)
    Y = disc_payoff(Z, prod, m).reshape(M, n_j)
    var = np.sum(Y.var(axis=1, ddof=1) / n_j) / M**2  # Var = (1/M²) Σ σ_j²/n_j
    return Y.mean(), np.sqrt(var)


def mc_sobol(prod, m, N, rng, replicas=16):
    """QMC Sobol brouillé (Owen) ; erreur-type estimée sur `replicas` brouillages indépendants."""
    k = max(int(np.floor(np.log2(max(N // replicas, 2)))), 1)
    est = []
    for _ in range(replicas):
        u = qmc.Sobol(d=prod.n_steps, scramble=True, seed=rng).random_base2(k)
        Z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        est.append(disc_payoff(Z, prod, m).mean())
    est = np.array(est)
    return est.mean(), est.std(ddof=1) / np.sqrt(replicas)


METHODS: dict[str, Callable] = {
    "Plain (brute force)": mc_plain,
    "Antithétique": mc_antithetic,
    "Variable de contrôle": mc_control_variate,
    "Importance sampling": mc_importance_sampling,
    "Stratifié": mc_stratified,
    "Quasi-MC (Sobol)": mc_sobol,
    "Antithétique + CV": mc_antithetic_cv,
}


# ----------------------------------------------------------------------------------------------
# Moteur de comparaison
# ----------------------------------------------------------------------------------------------
def run(prod, m, N, seed=42, methods=METHODS) -> list[Result]:
    out = []
    for i, (name, f) in enumerate(methods.items()):
        f(prod, m, 2_000, np.random.default_rng(0))   # échauffement (caches, imports) hors chrono
        rng = np.random.default_rng([seed, i])
        t0 = time.perf_counter()
        p, se = f(prod, m, N, rng)
        out.append(Result(name, p, se, time.perf_counter() - t0, N))
    return out


def reference_price(prod, m, seed=2026, n_ref=4_000_000):
    ref = prod.reference(m)
    if ref is not None:
        return ref, "formule fermée"
    p, se = mc_antithetic_cv(prod, m, n_ref, np.random.default_rng(seed))
    return p, f"MC antithétique+CV, N={n_ref:,.0f} (err.-type {se:.1e})".replace(",", " ")


def report(prod, m, results, ref, ref_src):
    base = results[0]
    print(f"\n=== {prod.name} | S0={m.S0}, r={m.r}, σ={m.sigma}, T={m.T} | N={base.n_paths:,} ===")
    print(f"Référence : {ref:.6f} ({ref_src})")
    hdr = f"{'Méthode':<22}{'Prix':>10}{'Err.-type':>11}{'IC 95 %':>23}{'Écart réf.':>12}{'Temps (s)':>11}{'VRF':>10}{'Efficacité':>12}"
    print(hdr + "\n" + "-" * len(hdr))
    rows = []
    for r in results:
        vrf = (base.stderr / r.stderr) ** 2
        eff = vrf * base.time / r.time
        ci = f"[{r.price - 1.96 * r.stderr:.4f} ; {r.price + 1.96 * r.stderr:.4f}]"
        print(f"{r.method:<22}{r.price:>10.4f}{r.stderr:>11.2e}{ci:>23}{r.price - ref:>12.2e}"
              f"{r.time:>11.3f}{vrf:>10.1f}{eff:>12.1f}")
        rows.append([prod.name, r.method, r.price, r.stderr, r.price - ref, r.time, vrf, eff])
    return rows


def convergence(prods, m, Ns=(1_000, 4_000, 16_000, 64_000, 256_000), seed=1, path="mc_convergence.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(prods), figsize=(5.2 * len(prods), 4.6), sharey=False)
    for ax, prod in zip(np.atleast_1d(axes), prods):
        for name in METHODS:
            se = [run(prod, m, N, seed, {name: METHODS[name]})[0].stderr for N in Ns]
            ax.loglog(Ns, se, marker="o", ms=3.5, lw=1.4, label=name)
        ax.loglog(Ns, se[0] * 0 + np.array(Ns, float) ** -0.5 * np.sqrt(Ns[0]) *
                  run(prod, m, Ns[0], seed, {"p": mc_plain})[0].stderr, "k:", lw=1, label="pente N^-1/2")
        ax.set_title(prod.name, fontsize=10)
        ax.set_xlabel("Nombre de trajectoires N")
        ax.grid(True, which="both", alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("Erreur-type de l'estimateur")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, fontsize=8.5, frameon=False)
    fig.suptitle("Convergence des estimateurs de Monte-Carlo (échelle log-log)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    print(f"\nGraphique de convergence enregistré : {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    m = Market()
    prods = [EuropeanCall(100.0), EuropeanCall(160.0, label="Call OTM"), AsianArithCall(100.0, 12)]
    rows = []
    for p in prods:
        ref, src = reference_price(p, m)
        rows += report(p, m, run(p, m, a.N, a.seed), ref, src)

    import csv
    with open("mc_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["produit", "methode", "prix", "erreur_type", "ecart_ref", "temps_s", "VRF", "efficacite"])
        w.writerows(rows)
    print("\nRésultats enregistrés : mc_results.csv")
    if not a.no_plot:
        convergence(prods, m)


if __name__ == "__main__":
    main()
