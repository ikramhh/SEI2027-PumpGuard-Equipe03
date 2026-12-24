# 04_Donnees — jeu de données de la pompe (Jalon 3, tâche 6.1)

**Nature :** jeu de données **synthétique**, généré par `generer_dataset.py` (graine 2026, reproductible).
Aucune mesure n'a été faite sur une pompe réelle.

**Méthode :** chaque échantillon simule une fenêtre de 1 s de l'Edge (100 mesures à 100 Hz des 3 axes
de l'accéléromètre, gravité de 1 g sur Z), une température de palier et un courant moteur, selon un modèle
physique simplifié de chaque état (fréquence de rotation 24,75 Hz) :

| Classe | Signal simulé |
|---|---|
| 0 `normal` | vibration résiduelle à 1x (< 0,025 g), 30 à 58 °C, courant ≈ 10 A |
| 1 `balourd` | vibration **radiale** (Y, Z) à 1x, 0,045 à 0,25 g |
| 2 `desalignement` | vibration **axiale** (X) à 1x et 2x, 0,045 à 0,22 g |
| 3 `cavitation` | vibration large bande aléatoire + chocs, **courant faible** (4,5 à 8,5 A) |
| 4 `surchauffe` | température 64 à 80 °C, vibration faible |

Bruit de capteur (0,002 à 0,006 g), résolution du DHT22 (0,1 °C) et de l'ADC (12 bits) inclus.
**Volume :** 3 000 échantillons (600 par classe).

## Variables de `dataset_pompe.csv`
| Colonne | Unité | Description |
|---|---|---|
| `rms_x_g`, `rms_y_g`, `rms_z_g` | g | RMS de l'accélération dynamique par axe sur 1 s (gravité retirée) |
| `temp_c` | °C | température du palier |
| `courant_a` | A | courant moteur moyen |
| `f_vib_x`, `f_vib_y`, `f_vib_z` | [0, 1] | RMS converti en mm/s (× 63,1) divisé par 11,2 mm/s, borné |
| `f_temp` | [0, 1] | (T − 20) / 60, borné |
| `f_courant` | [0, 1] | I / 20 A, borné |
| `classe`, `label` | – | étiquette (0 à 4) et son nom |

Les 5 colonnes `f_*` sont les entrées des modèles ; elles sont calculées **exactement comme dans le firmware**.

```bash
python3 generer_dataset.py              # 600 échantillons par classe
python3 generer_dataset.py --n 1000     # plus d'échantillons
```
