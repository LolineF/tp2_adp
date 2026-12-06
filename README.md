# TP Analyse de données et apprentissage : ACSIncome

Annalisa JOSSE et Loline FORNALIK, INSA Toulouse, 5SDBD, 2026-2027.

Travaux pratiques sur le jeu de données ACSIncome (Ding et al., NeurIPS 2021) :
prédire si un individu californien a un revenu annuel supérieur à 50 000 USD.

## Contenu

| Fichier | Description |
|---|---|
| `TP1.ipynb` | TP1 : analyse exploratoire des données |
| `TP2_Annalisa_JOSSE_Loline_FORNALIK.ipynb` | TP2 : prétraitement, Random Forest, AdaBoost, Gradient Boosting, équité et explicabilité (LIME, SHAP) |
| `figures_rapport.py` | Produit les cinq figures du rapport du TP2 à partir des résultats du notebook |
| `figures_rapport/` | Figures du rapport du TP2 |
| `requirements.txt` | Versions des bibliothèques utilisées |

## Données

Les données ne sont pas dans le dépôt. Il faut les placer dans le dossier
`Dataset/`, à côté des notebooks :

```
Dataset/
├── Data/
│   ├── California/acsincome_ca_features.csv
│   ├── California/acsincome_ca_labels.csv
│   ├── Colorado/acsincome_co_allfeatures.csv
│   ├── Colorado/acsincome_co_label.csv
│   ├── Nebraska/acsincome_ne_allfeatures.csv
│   └── Nebraska/acsincome_ne_label.csv
└── Description_data/   (documentation, dont 2018_ACS_Code_Lists.pdf)
```

## Installation et exécution

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace TP2_Annalisa_JOSSE_Loline_FORNALIK.ipynb
```

Le notebook du TP2 s'exécute de haut en bas en 45 minutes environ (la recherche
d'hyperparamètres est la partie la plus longue). Toutes les graines aléatoires
sont fixées à 42, les résultats sont donc reproductibles ; seuls les temps de
calcul varient selon la machine.

À la fin, le notebook enregistre ses résultats dans
`figures_rapport/donnees_figures.pkl` puis appelle `figures_rapport.py`. Une
fois ce fichier créé, les figures peuvent être régénérées seules :

```
python figures_rapport.py
```

Environnement utilisé : Python 3.11.9 sous Windows.
