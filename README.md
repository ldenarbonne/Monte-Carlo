# Monte-Carlo : comparaison des techniques de réduction de variance

Application Streamlit qui compare sept estimateurs de Monte-Carlo pour le pricing d'options
dans le modèle de Black-Scholes : plain (brute force), variables antithétiques, variable de contrôle,
importance sampling, échantillonnage stratifié, quasi-Monte-Carlo (Sobol brouillé) et la
combinaison antithétique + variable de contrôle.

**Produits** : call européen (référence par formule fermée) et call asiatique arithmétique
(référence par simulation de haute précision, avec l'asiatique géométrique comme variable de contrôle).

**Indicateurs** : prix, erreur-type, IC à 95 %, écart à la référence, temps de calcul,
facteur de réduction de variance (VRF) et efficacité corrigée du temps.

## Structure

```
├── app.py                 # interface Streamlit
├── mc_engine.py           # moteur de calcul (utilisable aussi en ligne de commande)
├── requirements.txt       # dépendances
└── .streamlit/config.toml # thème
```

## Lancement local

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Le moteur s'utilise aussi seul : `python mc_engine.py --N 100000 --seed 42`.

## Déploiement sur Streamlit Community Cloud

1. Pousser ce dépôt sur GitHub (public ou privé).
2. Se connecter à <https://share.streamlit.io> avec son compte GitHub.
3. Cliquer sur **Create app**, choisir le dépôt, la branche `main` et le fichier `app.py`.
4. Dans **Advanced settings**, choisir la version de Python (3.12 recommandée).
5. Cliquer sur **Deploy** : l'application est publiée sur un sous-domaine `*.streamlit.app`.

Chaque `git push` sur `main` redéploie automatiquement l'application.

## Références

- P. Glasserman, *Monte Carlo Methods in Financial Engineering*, Springer, 2003 (chapitres 4 et 5).
- A. Kemna & A. Vorst, « A pricing method for options based on average asset values »,
  *Journal of Banking & Finance*, 1990.

## Auteur

Laurent Motais de Narbonne — [LinkedIn](https://www.linkedin.com/in/laurent-motais-de-narbonne/)
