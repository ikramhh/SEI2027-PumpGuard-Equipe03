# 02_Code_Source/ia — entraînement des modèles (Jalon 3, tâches 6.2 et 6.3)

`entrainer.py` joue le rôle du **Cloud** : il entraîne tous les modèles sur `04_Donnees/dataset_pompe.csv`
(découpage stratifié 70 / 15 / 15 %, graine 2026), compresse le modèle de l'Edge et exporte chaque modèle
vers la couche qui l'exécute. `entrainement.ipynb` est la version notebook des mêmes étapes.

| Modèle | Rôle | Exécuté sur | Fichier produit |
|---|---|---|---|
| R0 règles Jalon 2 | référence sans apprentissage | Edge (J2) | – |
| M1 arbre de décision, profondeur 4 | modèle de référence | – | – |
| M2 MLP 5-16-8-5 (float32) | modèle avancé, avant compression | Cloud | – |
| M2q MLP int8 | **TinyML** : poids quantifiés int8, par couche | ESP32 | `../edge/modele_mlp.h` |
| M3 forêt aléatoire, 100 arbres | diagnostic du Fog | Docker | `../fog/service/modeles/rf_fog.joblib` |
| M4 gradient boosting, 200 itérations | diagnostic du Cloud | FastAPI | `../cloud/modeles/hgb_cloud.joblib` |

Résultats complets : `resultats/metriques.json` et matrices de confusion `resultats/confusion_*.png`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python ../../04_Donnees/generer_dataset.py
.venv/bin/python entrainer.py
```

**Compression (6.3).** Chaque matrice de poids W est remplacée par Wq = arrondi(W / e) avec
e = max|W| / 127 (int8 symétrique) ; les biais restent en float32. L'inférence C calcule
Σ Wq·x puis multiplie par e. Taille : 1 108 o (float32) → 376 o (int8), même exactitude sur le test.
La correspondance entre le C et l'émulation Python a été vérifiée sur les 3 000 échantillons (100 %).
