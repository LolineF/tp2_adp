"""Figures du rapport TP2.

Le notebook TP2_Leleux.ipynb enregistre les résultats nécessaires dans
figures_rapport/donnees_figures.pkl, puis appelle produire_figures().
Ce module peut aussi être exécuté seul : python figures_rapport.py
"""
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, ScalarFormatter

DOSSIER = "figures_rapport"
BLEU, ORANGE, GRIS, GRIS_FONCE = "#2563EB", "#D97706", "#94A3B8", "#475569"
COULEURS_MODELES = {"Random Forest": GRIS, "AdaBoost": ORANGE, "Gradient Boosting": BLEU}
MODELES = ["Random Forest", "AdaBoost", "Gradient Boosting"]
NOMS_FR = {
    "AGEP": "Âge", "WKHP": "Heures travaillées / semaine",
    "SCHL": "Niveau d’études", "OCCP": "Profession",
    "RELP": "Lien dans le ménage", "COW": "Statut d’emploi",
    "MAR": "Situation matrimoniale", "POBP": "Lieu de naissance",
    "RAC1P": "Catégorie raciale ACS", "SEX": "Sexe",
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.unicode_minus": True,
})


def fr(valeur, decimales, signe=False):
    """Nombre au format français : virgule décimale, vrai signe moins."""
    if abs(valeur) < 0.5 * 10 ** (-decimales):
        return f"{0:.{decimales}f}".replace(".", ",")
    texte = f"{valeur:{'+' if signe else ''}.{decimales}f}".replace(".", ",")
    return texte.replace("-", "−")


def _axes_en_francais(fig):
    """Graduations numériques avec virgule décimale."""
    def formatter(axe):
        def f(x, _):
            texte = f"{x:.10g}"
            if "e" in texte:
                return texte
            return texte.replace(".", ",").replace("-", "−")
        return FuncFormatter(f)

    for ax in fig.axes:
        for axe in (ax.xaxis, ax.yaxis):
            if isinstance(axe.get_major_formatter(), ScalarFormatter):
                axe.set_major_formatter(formatter(axe))


def _enregistrer(fig, nom, dossier, afficher):
    _axes_en_francais(fig)
    fig.savefig(os.path.join(dossier, f"{nom}.png"), dpi=200, bbox_inches="tight")
    if afficher:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------- figure 1
def figure_pretraitement(d, dossier, afficher):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), gridspec_kw={"width_ratios": [1, 1.2]})

    ax = axes[0]
    classes = ["Moins de 20", "20 à 199", "200 ou plus"]
    bornes = [0, 20, 200, np.inf]
    largeur = 0.38
    maximum = 0
    for decalage, (cle, libelle, couleur) in zip(
        [-largeur / 2, largeur / 2],
        [("effectifs_occp", "Professions (OCCP)", BLEU), ("effectifs_pobp", "Lieux de naissance (POBP)", ORANGE)],
    ):
        effectifs = d[cle]
        nombres = pd.cut(effectifs, bornes, right=False, labels=classes).value_counts().loc[classes]
        maximum = max(maximum, nombres.max())
        barres = ax.bar(np.arange(3) + decalage, nombres.values, largeur, color=couleur,
                        label=f"{libelle} : {len(effectifs)} codes")
        ax.bar_label(barres, padding=2, fontsize=8)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(classes)
    ax.set_ylim(0, maximum * 1.35)
    ax.set_xlabel("Nombre d’individus de la catégorie (jeu d’entraînement)")
    ax.set_ylabel("Nombre de catégories")
    ax.set_title("(a) De nombreuses professions et lieux de naissance sont rares")
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    comp = d["comparaison_encodage"]
    ordre = list(comp.index)
    marqueurs = {"Random Forest": "s", "AdaBoost": "^", "Gradient Boosting": "o"}
    for nom in MODELES:
        ax.scatter(comp.loc[ordre, nom], np.arange(len(ordre)), marker=marqueurs[nom], s=45,
                   color=COULEURS_MODELES[nom], edgecolor="black", linewidth=0.5, label=nom, zorder=3)
    retenu = ordre.index("Deux niveaux")
    ax.axhspan(retenu - 0.4, retenu + 0.4, color=BLEU, alpha=0.08, zorder=0)
    ax.set_yticks(np.arange(len(ordre)))
    ax.set_yticklabels([f"{e}\n({int(comp.loc[e, 'Colonnes'])} colonnes)" for e in ordre])
    ax.invert_yaxis()
    ax.set_xlabel("F1 sur la validation (hyperparamètres par défaut)")
    ax.set_title("(b) Seul l’encodage à deux niveaux améliore les 3 modèles")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, title=None, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _enregistrer(fig, "fig1_pretraitement", dossier, afficher)


# ---------------------------------------------------------------- figure 2
def figure_confusion_roc(d, dossier, afficher):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), gridspec_kw={"width_ratios": [1, 1.15]})

    ax = axes[0]
    matrice = d["matrice_confusion"]
    pourcentages = matrice / matrice.sum(axis=1, keepdims=True)
    ax.imshow(pourcentages, cmap="Blues", vmin=0, vmax=1)
    noms_cases = [["Vrais négatifs", "Faux positifs"], ["Faux négatifs", "Vrais positifs"]]
    for i in range(2):
        for j in range(2):
            effectif = f"{matrice[i, j]:,}".replace(",", " ")
            ax.text(j, i, f"{noms_cases[i][j]}\n{effectif}\n({fr(100 * pourcentages[i, j], 1)} %)",
                    ha="center", va="center", fontsize=9,
                    color="white" if pourcentages[i, j] > 0.5 else "#172033")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["≤ 50 000 USD", "> 50 000 USD"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["≤ 50 000 USD", "> 50 000 USD"], rotation=90, va="center")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("(a) Matrice de confusion du Gradient Boosting retenu")

    ax = axes[1]
    for nom in MODELES:
        r = d["roc"][nom]
        ax.plot(r["taux_fp"], r["taux_vp"], color=COULEURS_MODELES[nom], linewidth=2,
                label=f"{nom} (AUC = {fr(r['auc'], 3)})")
    vn, fp, fn, vp = d["matrice_confusion"].ravel()
    ax.scatter(fp / (fp + vn), vp / (vp + fn), color=BLEU, s=45, edgecolor="black", zorder=3,
               label="Gradient Boosting au seuil de 0,5")
    ax.plot([0, 1], [0, 1], linestyle="--", color=GRIS_FONCE, label="Classement aléatoire (AUC = 0,5)")
    ax.set_xlabel("Taux de faux positifs (1 − spécificité)")
    ax.set_ylabel("Taux de vrais positifs (rappel)")
    ax.set_title("(b) Courbes ROC des trois modèles optimisés")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)

    plt.tight_layout()
    _enregistrer(fig, "fig2_confusion_roc", dossier, afficher)


# ---------------------------------------------------------------- figure 3
def figure_equite(d, dossier, afficher):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})

    ax = axes[0]
    reels = d["taux_reels_sexe"]
    groupes = d["tableau_groupes"]
    lignes = [("Données réelles", reels["Hommes"], reels["Femmes"])]
    for nom in MODELES:
        t = groupes[groupes["Modèle"] == nom].set_index("Groupe SEX")
        lignes.append((nom, t.loc["Hommes", "Revenus prédits > 50k (%)"], t.loc["Femmes", "Revenus prédits > 50k (%)"]))
    x = np.arange(len(lignes))
    largeur = 0.38
    b1 = ax.bar(x - largeur / 2, [l[1] for l in lignes], largeur, color=GRIS_FONCE, label="Hommes")
    b2 = ax.bar(x + largeur / 2, [l[2] for l in lignes], largeur, color=ORANGE, label="Femmes")
    ax.bar_label(b1, labels=[fr(l[1], 1) for l in lignes], padding=2, fontsize=7.5)
    ax.bar_label(b2, labels=[fr(l[2], 1) for l in lignes], padding=2, fontsize=7.5)
    for i, (_, h, f) in enumerate(lignes):
        ax.text(i, max(h, f) + 5.5, f"écart : {fr(h - f, 1)} pts", ha="center", fontsize=8,
                fontweight="bold" if i == 0 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([l[0] for l in lignes])
    ax.set_ylabel("Part classée > 50 000 USD (%)")
    ax.set_ylim(0, 66)
    ax.set_title("(a) Parité démographique : les 3 modèles amplifient l’écart réel")
    ax.legend(loc="upper right", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    valeurs = d["tableau_cf"].set_index("Modèle").loc[MODELES, "Prédictions modifiées (%)"]
    barres = ax.barh(MODELES, valeurs, color=[COULEURS_MODELES[n] for n in MODELES])
    ax.bar_label(barres, labels=[f"{fr(v, 2)} %" for v in valeurs], padding=3, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, valeurs.max() * 1.3)
    ax.set_xlabel("Prédictions modifiées si seul le sexe est inversé (%)")
    ax.set_title(f"(b) Test contrefactuel ({d['n_test']:,} individus du test)".replace(",", " "))
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _enregistrer(fig, "fig3_equite", dossier, afficher)


# ---------------------------------------------------------------- figure 4
def figure_permutation(d, dossier, afficher):
    imp = d["importance"].sort_values("Importance moyenne")
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    barres = ax.barh([NOMS_FR[v] for v in imp["Variable"]], imp["Importance moyenne"],
                     xerr=imp["Écart-type"], capsize=3,
                     color=[ORANGE if v == "SEX" else BLEU for v in imp["Variable"]])
    ax.bar_label(barres, labels=[fr(v, 3) for v in imp["Importance moyenne"]], padding=6, fontsize=7.5)
    ax.set_xlabel("Baisse moyenne du F1 de test après permutation (± 1 écart-type, 5 répétitions)")
    ax.set_title(f"Importance par permutation du Gradient Boosting retenu (F1 initial : {fr(d['score_reference'], 3)})")
    ax.set_xlim(0, imp["Importance moyenne"].max() * 1.2)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _enregistrer(fig, "fig4_permutation", dossier, afficher)


# ---------------------------------------------------------------- figure 5
def figure_lime_shap(d, dossier, afficher):
    variables = d["variables"]
    individus = d["individus"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.7), sharey=True)
    etiquettes = [
        f"n° {ind['id']}\n{ind['sexe']}\n{ind['age']} ans\n"
        + (f"P = {fr(100 * ind['proba'], 1)} %" if ind["proba"] >= 0.001 else "P < 0,1 %")
        + f"\n{'bien classé' if ind['reel'] == ind['predit'] else 'mal classé'}"
        for ind in individus
    ]
    for ax, matrice, titre, unite, decimales in [
        (axes[0], d["matrice_lime"], "(a) LIME : poids de l’approximation linéaire locale", "Poids LIME", 2),
        (axes[1], d["matrice_shap"], "(b) SHAP : contribution à la probabilité (points de %)", "Points de pourcentage", 1),
    ]:
        limite = float(np.nanmax(np.abs(matrice)))
        cmap = plt.get_cmap("RdBu").copy()
        cmap.set_bad("#E5E7EB")
        image = ax.imshow(np.ma.masked_invalid(matrice), cmap=cmap, vmin=-limite, vmax=limite, aspect="auto")
        for i in range(matrice.shape[0]):
            for j in range(matrice.shape[1]):
                v = matrice[i, j]
                ax.text(j, i, "n.d." if np.isnan(v) else fr(v, decimales, signe=True), ha="center", va="center",
                        fontsize=8, color="white" if abs(v) > 0.6 * limite else "#172033")
        ax.set_yticks(np.arange(len(variables)))
        ax.set_yticklabels([NOMS_FR[v] for v in variables])
        ax.set_xticks(np.arange(len(individus)))
        ax.set_xticklabels(etiquettes, fontsize=7.5)
        ax.set_title(titre)
        barre = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.02)
        barre.set_label(unite)
    plt.tight_layout()
    _enregistrer(fig, "fig5_lime_shap", dossier, afficher)


def produire_figures(dossier=DOSSIER, afficher=True):
    with open(os.path.join(dossier, "donnees_figures.pkl"), "rb") as f:
        d = pickle.load(f)
    figure_pretraitement(d, dossier, afficher)
    figure_confusion_roc(d, dossier, afficher)
    figure_equite(d, dossier, afficher)
    figure_permutation(d, dossier, afficher)
    figure_lime_shap(d, dossier, afficher)


if __name__ == "__main__":
    produire_figures(afficher=False)
    print("Figures enregistrées dans", DOSSIER)
