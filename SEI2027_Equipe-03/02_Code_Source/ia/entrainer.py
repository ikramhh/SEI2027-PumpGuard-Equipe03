#!/usr/bin/env python3
# =============================================================================
#  Projet  : Maintenance prédictive d'une pompe industrielle (AIoT Edge-Fog-Cloud)
#  Fichier : 02_Code_Source/ia/entrainer.py                        Jalon 3
#  Rôle    : entraînement "côté Cloud" des modèles (tâches 6.2 et 6.3)
#
#   Modèles comparés (mêmes données, même découpage) :
#     R0  règles à seuils du Jalon 2 (référence sans apprentissage)
#     M1  arbre de décision, profondeur 4 (modèle de référence)
#     M2  perceptron multicouche 5-16-8-5 (modèle avancé, destiné à l'Edge)
#         -> compressé : poids quantifiés en int8 (tâche 6.3), exporté en C
#     M3  forêt aléatoire, 100 arbres (déployée sur le Fog)
#     M4  gradient boosting d'histogrammes (déployé sur le Cloud)
#
#   Sorties :
#     02_Code_Source/edge/modele_mlp.h          poids int8 + inférence C (Edge)
#     02_Code_Source/fog/service/modeles/       forêt aléatoire (Fog)
#     02_Code_Source/cloud/modeles/             gradient boosting + forêt (Cloud)
#     02_Code_Source/ia/resultats/              métriques, matrices de confusion
#
#  Usage : python entrainer.py      (après python ../../04_Donnees/generer_dataset.py)
# =============================================================================
import json
import math
import os
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, "..", ".."))
CSV = os.path.join(RACINE, "04_Donnees", "dataset_pompe.csv")
DOSSIER_RES = os.path.join(ICI, "resultats")
EDGE_H = os.path.join(RACINE, "02_Code_Source", "edge", "modele_mlp.h")
DOSSIER_FOG = os.path.join(RACINE, "02_Code_Source", "fog", "service", "modeles")
DOSSIER_CLOUD = os.path.join(RACINE, "02_Code_Source", "cloud", "modeles")

CLASSES = ["normal", "balourd", "desalignement", "cavitation", "surchauffe"]
CARACTERISTIQUES = ["f_vib_x", "f_vib_y", "f_vib_z", "f_temp", "f_courant"]
GRAINE = 2026
VERSION_MODELES = "j3-1"

K_G_VERS_MMS = 9.80665 * 1000.0 / (2.0 * math.pi * 24.75)
VIB_MAX_MMS, TEMP_MIN_C, TEMP_MAX_C, I_PLEINE_ECH_A = 11.2, 20.0, 80.0, 20.0

# Scénarios reproduits dans Wokwi (curseurs statiques) : vérification de cohérence
SCENARIOS_WOKWI = {
    "normal (0 g, 45 °C, 10,15 A)":            (0.0, 0.0, 0.0, 45.0, 10.15),
    "balourd (Y = 0,15 g)":                    (0.0, 0.15, 0.0, 45.0, 10.15),
    "desalignement (X = 0,10 g)":              (0.10, 0.0, 0.0, 45.0, 10.15),
    "cavitation (X = 0,05 g, 6,8 A)":          (0.05, 0.0, 0.0, 45.0, 6.82),
    "surchauffe (DHT22 = 78 °C)":              (0.0, 0.0, 0.0, 78.0, 9.85),
}


def vecteur(rx, ry, rz, temp, courant):
    """Même normalisation que le firmware (RMS par axe en g -> [0, 1])."""
    b = lambda v: min(max(v, 0.0), 1.0)
    return [b(rx * K_G_VERS_MMS / VIB_MAX_MMS), b(ry * K_G_VERS_MMS / VIB_MAX_MMS),
            b(rz * K_G_VERS_MMS / VIB_MAX_MMS), b((temp - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C)),
            b(courant / I_PLEINE_ECH_A)]


# -----------------------------------------------------------------------------
# R0 : règles du Jalon 2 (diagnostiquer() du firmware), appliquées aux RMS par axe
# -----------------------------------------------------------------------------
def regles_j2(row):
    vrms = math.sqrt(row.rms_x_g ** 2 + row.rms_y_g ** 2 + row.rms_z_g ** 2) * K_G_VERS_MMS
    if row.temp_c >= 65.0:
        return 4
    if vrms >= 2.8:
        if row.courant_a < 8.5:
            return 3
        if row.rms_x_g > row.rms_y_g and row.rms_x_g > row.rms_z_g:
            return 2
        return 1
    return 0


# -----------------------------------------------------------------------------
# Compression du MLP : quantification symétrique int8 des poids, par couche
# -----------------------------------------------------------------------------
def quantifier(mlp):
    couches = []
    for W, b in zip(mlp.coefs_, mlp.intercepts_):
        echelle = float(np.max(np.abs(W)) / 127.0)
        Wq = np.clip(np.round(W / echelle), -127, 127).astype(np.int8)
        couches.append((Wq, echelle, b.astype(np.float32)))
    return couches


def inferer_int8(couches, X):
    """Émulation exacte de l'inférence C : poids int8 x échelle, biais float, ReLU."""
    a = np.asarray(X, dtype=np.float32)
    for i, (Wq, e, b) in enumerate(couches):
        a = (a @ Wq.astype(np.float32)) * np.float32(e) + b
        if i < len(couches) - 1:
            a = np.maximum(a, 0.0)
    return a


def exporter_c(couches, chemin, meta):
    tailles = [couches[0][0].shape[0]] + [W.shape[1] for W, _, _ in couches]
    L = []
    L.append("// =============================================================================")
    L.append("//  Fichier : 02_Code_Source/edge/modele_mlp.h        GÉNÉRÉ par ia/entrainer.py")
    L.append("//  Modèle  : perceptron multicouche %s, ReLU, poids quantifiés int8" % "-".join(map(str, tailles)))
    L.append("//  Version : %s | exactitude test float %.2f %% | int8 %.2f %%" %
             (VERSION_MODELES, 100 * meta["acc_float"], 100 * meta["acc_int8"]))
    L.append("//  Entrées : f_vib_x, f_vib_y, f_vib_z, f_temp, f_courant (normalisées dans [0, 1])")
    L.append("//  Sorties : %s" % ", ".join(CLASSES))
    L.append("//  Ne pas modifier à la main : relancer entrainer.py puis recopier ce fichier.")
    L.append("// =============================================================================")
    L.append("#pragma once")
    L.append("#include <stdint.h>")
    L.append("#include <math.h>")
    L.append("")
    L.append("#define MLP_VERSION \"%s\"" % VERSION_MODELES)
    L.append("#define MLP_N_ENTREES %d" % tailles[0])
    L.append("#define MLP_N_CLASSES %d" % tailles[-1])
    L.append("static const char* const MLP_CLASSES[MLP_N_CLASSES] = { %s };" %
             ", ".join('"%s"' % c for c in CLASSES))
    L.append("")
    for i, (Wq, e, b) in enumerate(couches):
        n_in, n_out = Wq.shape
        L.append("// Couche %d : %d -> %d  (poids[sortie][entrée], valeur réelle = poids x echelle)" % (i + 1, n_in, n_out))
        L.append("static const float   MLP_E%d = %.9ef;" % (i + 1, e))
        lignes = []
        for o in range(n_out):
            lignes.append("  { " + ", ".join("%4d" % v for v in Wq[:, o]) + " }")
        L.append("static const int8_t  MLP_W%d[%d][%d] = {\n%s\n};" % (i + 1, n_out, n_in, ",\n".join(lignes)))
        L.append("static const float   MLP_B%d[%d] = { %s };" % (i + 1, n_out, ", ".join("%.7ef" % v for v in b)))
        L.append("")
    n1, n2, n3 = tailles[1], tailles[2], tailles[3]
    L.append("// Inférence : renvoie l'indice de la classe prédite et sa probabilité (softmax)")
    L.append("static int mlpPredire(const float x[MLP_N_ENTREES], float* confiance) {")
    L.append("  float h1[%d], h2[%d], z[%d];" % (n1, n2, n3))
    L.append("  for (int o = 0; o < %d; o++) {" % n1)
    L.append("    float s = 0.0f;")
    L.append("    for (int i = 0; i < MLP_N_ENTREES; i++) s += (float)MLP_W1[o][i] * x[i];")
    L.append("    s = s * MLP_E1 + MLP_B1[o];")
    L.append("    h1[o] = s > 0.0f ? s : 0.0f;                       // ReLU")
    L.append("  }")
    L.append("  for (int o = 0; o < %d; o++) {" % n2)
    L.append("    float s = 0.0f;")
    L.append("    for (int i = 0; i < %d; i++) s += (float)MLP_W2[o][i] * h1[i];" % n1)
    L.append("    s = s * MLP_E2 + MLP_B2[o];")
    L.append("    h2[o] = s > 0.0f ? s : 0.0f;")
    L.append("  }")
    L.append("  int meilleure = 0;")
    L.append("  for (int o = 0; o < %d; o++) {" % n3)
    L.append("    float s = 0.0f;")
    L.append("    for (int i = 0; i < %d; i++) s += (float)MLP_W3[o][i] * h2[i];" % n2)
    L.append("    z[o] = s * MLP_E3 + MLP_B3[o];")
    L.append("    if (z[o] > z[meilleure]) meilleure = o;")
    L.append("  }")
    L.append("  float somme = 0.0f;                                  // softmax stable")
    L.append("  for (int o = 0; o < %d; o++) somme += expf(z[o] - z[meilleure]);" % n3)
    L.append("  if (confiance) *confiance = 1.0f / somme;")
    L.append("  return meilleure;")
    L.append("}")
    with open(chemin, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def temps_inference_us(predire, X, repetitions=3):
    """Temps moyen par échantillon, prédiction une par une (comme en flux réel). [M] sur PC."""
    meilleur = float("inf")
    for _ in range(repetitions):
        t0 = time.perf_counter()
        for x in X:
            predire(x.reshape(1, -1))
        meilleur = min(meilleur, (time.perf_counter() - t0) / len(X) * 1e6)
    return round(meilleur, 1)


def evaluer(nom, y_vrai, y_pred):
    return {
        "modele": nom,
        "exactitude": round(float(accuracy_score(y_vrai, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_vrai, y_pred, average="macro")), 4),
        "matrice_confusion": confusion_matrix(y_vrai, y_pred, labels=range(len(CLASSES))).tolist(),
    }


def tracer_matrice(nom, mat, chemin):
    os.environ["MPLBACKEND"] = "Agg"        # rendu sans écran (terminal, Docker, Colab)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mat = np.asarray(mat)
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=130)
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(nom, fontsize=10)
    seuil = mat.max() / 2
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if mat[i, j] > seuil else "black")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def main():
    os.makedirs(DOSSIER_RES, exist_ok=True)
    os.makedirs(DOSSIER_FOG, exist_ok=True)
    os.makedirs(DOSSIER_CLOUD, exist_ok=True)

    d = pd.read_csv(CSV)
    X = d[CARACTERISTIQUES].to_numpy(dtype=np.float32)
    y = d["classe"].to_numpy()
    idx = np.arange(len(d))
    i_app, i_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=GRAINE)
    i_val, i_test = train_test_split(i_tmp, test_size=0.50, stratify=y[i_tmp], random_state=GRAINE)
    Xa, ya, Xv, yv, Xt, yt = X[i_app], y[i_app], X[i_val], y[i_val], X[i_test], y[i_test]
    print(f"Données : {len(d)} échantillons -> apprentissage {len(i_app)}, validation {len(i_val)}, test {len(i_test)}")

    resultats = []

    # R0 - règles du Jalon 2
    y_r0 = np.array([regles_j2(r) for r in d.iloc[i_test].itertuples()])
    r = evaluer("R0 Règles Jalon 2", yt, y_r0)
    r.update({"placement": "Edge (Jalon 2)", "parametres": 0, "taille_octets": 0, "inference_us_pc": None})
    resultats.append(r)

    # M1 - arbre de décision (référence)
    arbre = DecisionTreeClassifier(max_depth=4, random_state=GRAINE).fit(Xa, ya)
    r = evaluer("M1 Arbre de décision (prof. 4)", yt, arbre.predict(Xt))
    r.update({"placement": "référence", "parametres": int(arbre.tree_.node_count),
              "taille_octets": None, "inference_us_pc": temps_inference_us(arbre.predict, Xt[:300])})
    resultats.append(r)

    # M2 - MLP (Edge) : sélection sur la validation, puis compression int8
    mlp = MLPClassifier(hidden_layer_sizes=(16, 8), activation="relu", solver="adam",
                        alpha=1e-3, learning_rate_init=3e-3, max_iter=1500,
                        early_stopping=True, validation_fraction=0.15, n_iter_no_change=40,
                        random_state=GRAINE).fit(Xa, ya)
    n_param = int(sum(W.size + b.size for W, b in zip(mlp.coefs_, mlp.intercepts_)))
    acc_val = accuracy_score(yv, mlp.predict(Xv))
    r = evaluer("M2 MLP 5-16-8-5 float32", yt, mlp.predict(Xt))
    r.update({"placement": "Cloud (avant compression)", "parametres": n_param,
              "taille_octets": 4 * n_param, "inference_us_pc": temps_inference_us(mlp.predict, Xt[:300]),
              "exactitude_validation": round(float(acc_val), 4)})
    resultats.append(r)
    acc_float = r["exactitude"]

    couches = quantifier(mlp)
    y_q = np.argmax(inferer_int8(couches, Xt), axis=1)
    n_poids = sum(W.size for W, _, _ in couches)
    n_biais = sum(b.size for _, _, b in couches)
    taille_q = n_poids * 1 + n_biais * 4 + len(couches) * 4
    r = evaluer("M2q MLP 5-16-8-5 int8 (TinyML)", yt, y_q)
    r.update({"placement": "Edge (ESP32)", "parametres": n_param, "taille_octets": int(taille_q),
              "inference_us_pc": None,
              "accord_float_int8": round(float(np.mean(y_q == mlp.predict(Xt))), 4)})
    resultats.append(r)
    exporter_c(couches, EDGE_H, {"acc_float": acc_float, "acc_int8": r["exactitude"]})

    # M3 - forêt aléatoire (Fog)
    foret = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=GRAINE, n_jobs=1).fit(Xa, ya)
    chemin_rf = os.path.join(DOSSIER_FOG, "rf_fog.joblib")
    joblib.dump(foret, chemin_rf, compress=3)
    r = evaluer("M3 Forêt aléatoire (100 arbres)", yt, foret.predict(Xt))
    r.update({"placement": "Fog (Docker)", "parametres": int(sum(e.tree_.node_count for e in foret.estimators_)),
              "taille_octets": os.path.getsize(chemin_rf),
              "inference_us_pc": temps_inference_us(foret.predict, Xt[:100])})
    resultats.append(r)

    # M4 - gradient boosting (Cloud)
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=GRAINE).fit(Xa, ya)
    chemin_hgb = os.path.join(DOSSIER_CLOUD, "hgb_cloud.joblib")
    joblib.dump(hgb, chemin_hgb, compress=3)
    r = evaluer("M4 Gradient boosting (200 itérations)", yt, hgb.predict(Xt))
    r.update({"placement": "Cloud (FastAPI)", "parametres": None,
              "taille_octets": os.path.getsize(chemin_hgb),
              "inference_us_pc": temps_inference_us(hgb.predict, Xt[:100])})
    resultats.append(r)

    # Le Cloud distribue la forêt au Fog (flux descendant des modèles)
    shutil.copy(chemin_rf, os.path.join(DOSSIER_CLOUD, "rf_fog.joblib"))
    meta = {
        "version": VERSION_MODELES,
        "caracteristiques": CARACTERISTIQUES,
        "classes": CLASSES,
        "genere_le": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fichiers": {"fog": "rf_fog.joblib", "cloud": "hgb_cloud.joblib"},
        "exactitude_test": {r["modele"]: r["exactitude"] for r in resultats},
    }
    for dossier in (DOSSIER_FOG, DOSSIER_CLOUD):
        with open(os.path.join(dossier, "modeles.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)

    # Cohérence avec les essais Wokwi (valeurs statiques des curseurs)
    verif = {}
    for nom, (rx, ry, rz, t, i) in SCENARIOS_WOKWI.items():
        v = np.array([vecteur(rx, ry, rz, t, i)], dtype=np.float32)
        z = inferer_int8(couches, v)[0]
        p = np.exp(z - z.max()); p /= p.sum()
        verif[nom] = {
            "edge_int8": CLASSES[int(np.argmax(z))], "confiance_edge": round(float(p.max()), 3),
            "fog_rf": CLASSES[int(foret.predict(v)[0])], "cloud_hgb": CLASSES[int(hgb.predict(v)[0])],
        }

    with open(os.path.join(DOSSIER_RES, "metriques.json"), "w", encoding="utf-8") as fh:
        json.dump({"version": VERSION_MODELES, "decoupage": {"apprentissage": len(i_app), "validation": len(i_val),
                   "test": len(i_test)}, "resultats": resultats, "scenarios_wokwi": verif},
                  fh, ensure_ascii=False, indent=2)
    for r in resultats:
        nom_fichier = "confusion_" + r["modele"].split()[0] + ".png"
        tracer_matrice(r["modele"], r["matrice_confusion"], os.path.join(DOSSIER_RES, nom_fichier))

    print("\nRésultats sur le jeu de test (%d échantillons) :" % len(i_test))
    print(f"{'Modèle':40s} {'Exact.':>7s} {'F1 macro':>9s} {'Taille':>10s} {'Inf. PC':>9s}  Placement")
    for r in resultats:
        taille = "-" if not r["taille_octets"] else f"{r['taille_octets']} o"
        inf = "-" if r["inference_us_pc"] is None else f"{r['inference_us_pc']} us"
        print(f"{r['modele']:40s} {100 * r['exactitude']:6.2f}% {100 * r['f1_macro']:8.2f}% {taille:>10s} {inf:>9s}  {r['placement']}")
    print("\nAccord float32 / int8 du MLP : %.2f %%" % (100 * resultats[3]["accord_float_int8"]))
    print("\nScénarios Wokwi :")
    for nom, v in verif.items():
        print(f"  {nom:36s} Edge={v['edge_int8']:14s} ({v['confiance_edge']:.2f})  Fog={v['fog_rf']:14s} Cloud={v['cloud_hgb']}")
    print(f"\nFichiers écrits :\n  {EDGE_H}\n  {chemin_rf}\n  {chemin_hgb}\n  {DOSSIER_RES}/")


if __name__ == "__main__":
    main()
