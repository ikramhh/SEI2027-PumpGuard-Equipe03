#!/usr/bin/env python3
# =============================================================================
#  Projet  : Maintenance prédictive d'une pompe industrielle (AIoT Edge-Fog-Cloud)
#  Fichier : 04_Donnees/generer_dataset.py                        Jalon 3
#  Rôle    : génération d'un jeu de données SYNTHÉTIQUE étiqueté (tâche 6.1)
#
#  Principe
#  --------
#  Pour chaque échantillon, on simule une fenêtre de 1 s de l'Edge : 100 mesures
#  à 100 Hz des 3 axes de l'accéléromètre (en g, gravité de 1 g sur Z incluse),
#  plus une température de palier et un courant moteur. Les signaux suivent des
#  modèles physiques simplifiés de chaque défaillance (fréquence de rotation
#  f = 24,75 Hz, pompe 4 pôles à 1 485 tr/min) :
#    normal         : faible vibration résiduelle à 1x, courant nominal ~ 10 A
#    balourd        : vibration radiale (Y, Z) dominante à 1x
#    desalignement  : vibration axiale (X) dominante à 1x et 2x
#    cavitation     : vibration large bande aléatoire + chocs, courant faible
#    surchauffe     : température du palier élevée, vibration faible
#  Les caractéristiques sont ensuite calculées EXACTEMENT comme dans le
#  firmware (sketch.ino) : retrait de la gravité, RMS par axe sur la fenêtre,
#  conversion en mm/s (x 63,1) puis normalisation min-max dans [0, 1].
#
#  Limite : ces données sont générées, pas mesurées sur une vraie pompe.
#  Elles servent à construire et comparer le pipeline IA en simulation.
#
#  Usage : python generer_dataset.py            (crée dataset_pompe.csv)
#          python generer_dataset.py --n 800 --graine 7
# =============================================================================
import argparse
import csv
import math
import os

import numpy as np

FS_HZ = 100.0                 # fréquence d'échantillonnage de taskAcq
N_FENETRE = 100               # 100 échantillons = 1 s (comme FENETRE_N)
F_ROT_HZ = 24.75              # fréquence de rotation de la pompe
G0 = 9.80665
K_G_VERS_MMS = G0 * 1000.0 / (2.0 * math.pi * F_ROT_HZ)   # ~ 63,1
VIB_MAX_MMS = 11.2            # borne haute de normalisation (zone D ISO 10816-3)
TEMP_MIN_C, TEMP_MAX_C = 20.0, 80.0
I_PLEINE_ECH_A = 20.0

CLASSES = ["normal", "balourd", "desalignement", "cavitation", "surchauffe"]
CARACTERISTIQUES = ["f_vib_x", "f_vib_y", "f_vib_z", "f_temp", "f_courant"]


def caracteristiques(ax, ay, az, temp_c, courant_a):
    """Vecteur d'entrée du modèle, identique au calcul fait dans le firmware.
    ax, ay, az : tableaux des 100 accélérations (g) ; temp_c, courant_a : scalaires."""
    dx, dy, dz = np.asarray(ax), np.asarray(ay), np.asarray(az) - 1.0
    rms = [math.sqrt(float(np.mean(d * d))) for d in (dx, dy, dz)]
    f_vib = [min(max(r * K_G_VERS_MMS / VIB_MAX_MMS, 0.0), 1.0) for r in rms]
    f_temp = min(max((temp_c - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C), 0.0), 1.0)
    f_courant = min(max(courant_a / I_PLEINE_ECH_A, 0.0), 1.0)
    return f_vib + [f_temp, f_courant], rms


def simuler_fenetre(classe, rng):
    """Renvoie (ax, ay, az, temp_c, courant_a) pour une fenêtre de 1 s."""
    t = np.arange(N_FENETRE) / FS_HZ
    w = 2.0 * math.pi * F_ROT_HZ
    phi = rng.uniform(0, 2 * math.pi)
    bruit = rng.uniform(0.002, 0.006)                       # bruit du capteur (g)
    ax = rng.normal(0, bruit, N_FENETRE)
    ay = rng.normal(0, bruit, N_FENETRE)
    az = 1.0 + rng.normal(0, bruit, N_FENETRE)
    temp = rng.uniform(30.0, 58.0)
    courant = rng.normal(10.0, 0.5)

    if classe == "normal":
        a = rng.uniform(0.0, 0.025)                          # vibration résiduelle < 1,6 mm/s
        ay += a * np.sin(w * t + phi)
        az += a * rng.uniform(0.3, 1.0) * np.cos(w * t + phi)
        ax += a * rng.uniform(0.0, 0.4) * np.sin(w * t + phi)

    elif classe == "balourd":
        a = rng.uniform(0.045, 0.25)                         # force centrifuge : radiale, à 1x
        ay += a * np.sin(w * t + phi)
        az += a * rng.uniform(0.0, 1.0) * np.cos(w * t + phi)
        ax += a * rng.uniform(0.0, 0.35) * np.sin(w * t + phi)
        courant = rng.uniform(9.0, 12.0)
        temp = rng.uniform(30.0, 60.0)

    elif classe == "desalignement":
        a = rng.uniform(0.045, 0.22)                         # axiale (X) dominante, 1x et 2x
        ax += a * (0.6 * np.sin(w * t + phi) + 0.8 * np.sin(2 * w * t + 2 * phi))
        ay += a * rng.uniform(0.0, 0.6) * np.sin(w * t + phi + 0.5)
        az += a * rng.uniform(0.0, 0.6) * np.cos(w * t + phi)
        courant = rng.uniform(9.5, 12.5)
        temp = rng.uniform(32.0, 62.0)

    elif classe == "cavitation":
        sigma = rng.uniform(0.02, 0.08)                      # large bande, non périodique
        poids = rng.uniform(0.0, 1.0, 3)
        poids[rng.integers(0, 3)] = 1.0                      # au moins un axe excité
        ax += sigma * poids[0] * rng.normal(0, 1, N_FENETRE)
        ay += sigma * poids[1] * rng.normal(0, 1, N_FENETRE)
        az += sigma * poids[2] * rng.normal(0, 1, N_FENETRE)
        for _ in range(rng.integers(1, 5)):                  # implosions de bulles : chocs
            k = rng.integers(0, N_FENETRE)
            ax[k] += rng.normal(0, 3 * sigma)
            ay[k] += rng.normal(0, 3 * sigma)
        courant = rng.uniform(4.5, 8.5) + rng.normal(0, 0.3)  # débit et couple réduits
        temp = rng.uniform(30.0, 58.0)

    elif classe == "surchauffe":
        a = rng.uniform(0.0, 0.035)                          # lubrification dégradée du palier
        ay += a * np.sin(w * t + phi)
        az += a * rng.uniform(0.3, 1.0) * np.cos(w * t + phi)
        temp = rng.uniform(64.0, 80.0)
        courant = rng.uniform(9.0, 12.0)

    else:
        raise ValueError(classe)

    # Le DHT22 a une résolution de 0,1 °C et le potentiomètre est lu sur 12 bits
    temp = round(temp + rng.normal(0, 0.3), 1)
    courant = round(max(courant, 0.6) * 4095 / I_PLEINE_ECH_A) * I_PLEINE_ECH_A / 4095
    return ax, ay, az, temp, courant


def main():
    p = argparse.ArgumentParser(description="Génère le jeu de données synthétique de la pompe")
    p.add_argument("--n", type=int, default=600, help="échantillons par classe (défaut 600, soit 3 000)")
    p.add_argument("--graine", type=int, default=2026, help="graine aléatoire (reproductibilité)")
    p.add_argument("--sortie", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_pompe.csv"))
    args = p.parse_args()

    rng = np.random.default_rng(args.graine)
    lignes = []
    for c, nom in enumerate(CLASSES):
        for _ in range(args.n):
            ax, ay, az, temp, courant = simuler_fenetre(nom, rng)
            f, rms = caracteristiques(ax, ay, az, temp, courant)
            lignes.append([round(v, 5) for v in rms] + [temp, round(courant, 3)] +
                          [round(v, 5) for v in f] + [c, nom])
    rng.shuffle(lignes)

    entete = ["rms_x_g", "rms_y_g", "rms_z_g", "temp_c", "courant_a"] + CARACTERISTIQUES + ["classe", "label"]
    with open(args.sortie, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(entete)
        w.writerows(lignes)
    print(f"{len(lignes)} échantillons ({args.n} par classe, {len(CLASSES)} classes) écrits dans {args.sortie}")


if __name__ == "__main__":
    main()
