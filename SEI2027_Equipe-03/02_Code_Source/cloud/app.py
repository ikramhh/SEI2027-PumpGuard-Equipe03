#!/usr/bin/env python3
# =============================================================================
#  Projet  : Maintenance prédictive d'une pompe industrielle (AIoT Edge-Fog-Cloud)
#  Fichier : 02_Code_Source/cloud/app.py                         Jalon 3
#  Rôle    : API REST du Cloud (FastAPI + SQLite)
#    POST /api/mesures              reçoit et historise les mesures du Fog
#                                   (+ diagnostic IA du Cloud : gradient boosting)
#    GET  /api/mesures/dernieres    consulte les N dernières mesures
#    GET  /api/config/{device}      seuils courants (flux descendant vers le Fog/Edge)
#    PUT  /api/config/{device}      modifie les seuils (nouvelle version)
#    POST /api/predict              diagnostic IA à la demande (scénario « tout Cloud »)
#    GET  /api/modeles/meta         version des modèles entraînés (ia/entrainer.py)
#    GET  /api/modeles/fichier/fog  téléchargement du modèle du Fog (flux descendant)
#    GET  /dashboard                tableau de bord web (score, capteurs, diagnostics IA)
#    GET  /api/sante                état du service (supervision)
#  Lancement : uvicorn app:app --host 0.0.0.0 --port 8000
#  Documentation interactive : http://localhost:8000/docs
# =============================================================================
import json
import math
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

DB_PATH = os.getenv("CLOUD_DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cloud.db"))
API_KEY = os.getenv("CLOUD_API_KEY", "")     # vide = pas d'authentification (développement)
MODELES_DIR = os.getenv("CLOUD_MODELES_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeles"))

# Normalisation des entrées des modèles IA (identique au firmware et au jeu de données)
K_G_VERS_MMS = 9.80665 * 1000.0 / (2.0 * math.pi * 24.75)
VIB_MAX_MMS, TEMP_MIN_C, TEMP_MAX_C, I_PLEINE_ECH_A = 11.2, 20.0, 80.0, 20.0

SEUILS_DEFAUT = {
    "vib_avert_mms": 2.8, "vib_crit_mms": 4.5,       # ISO 10816-3, groupe 2, massif rigide
    "temp_avert_c": 65.0, "temp_crit_c": 75.0,
    "i_min_a": 3.0, "i_max_avert_a": 14.0, "i_max_crit_a": 17.0,
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS mesures (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    fog_uid          TEXT UNIQUE NOT NULL,
    device           TEXT NOT NULL,
    type             TEXT NOT NULL,
    ts               INTEGER,
    recu_fog_ms      INTEGER,
    recu_cloud_ms    INTEGER NOT NULL,
    lat_edge_fog_ms  INTEGER,
    lat_fog_cloud_ms INTEGER,
    score_brut       REAL,
    score_sante      REAL,
    etat_sante       TEXT,
    tendance_pct_min REAL,
    etat_edge        INTEGER,
    defaut           TEXT,
    vib_vrms_mms     REAL,
    temp_c           REAL,
    courant_a        REAL,
    payload          TEXT NOT NULL,
    ia_edge          TEXT,
    ia_edge_conf     REAL,
    ia_fog           TEXT,
    ia_cloud         TEXT,
    ia_cloud_conf    REAL
);
CREATE INDEX IF NOT EXISTS idx_mesures_device_id ON mesures(device, id DESC);
CREATE TABLE IF NOT EXISTS config (
    device     TEXT PRIMARY KEY,
    version    INTEGER NOT NULL,
    seuils     TEXT NOT NULL,
    maj_ms     INTEGER NOT NULL
);
"""

verrou = threading.Lock()
db: Optional[sqlite3.Connection] = None
modele_cloud = None          # gradient boosting (hgb_cloud.joblib)
meta_modeles: Dict[str, Any] = {}


def maintenant_ms() -> int:
    return int(time.time() * 1000)


@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    global db
    db = sqlite3.connect(DB_PATH, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL;")
    db.executescript(SCHEMA)
    for col, typ in (("ia_edge", "TEXT"), ("ia_edge_conf", "REAL"), ("ia_fog", "TEXT"),
                     ("ia_cloud", "TEXT"), ("ia_cloud_conf", "REAL")):
        try:                                     # base créée au Jalon 2 : ajout des colonnes IA
            db.execute(f"ALTER TABLE mesures ADD COLUMN {col} {typ}")
        except sqlite3.OperationalError:
            pass
    db.commit()
    charger_modeles()
    print(f"[CLOUD] Base SQLite : {DB_PATH} | authentification API : {'activée' if API_KEY else 'désactivée'}")
    yield
    db.close()


app = FastAPI(
    title="API Cloud - Maintenance prédictive pompe (M2 I2A UMBB)",
    version="1.1.0-J3",
    description="Historisation centralisée des mesures du Fog, diagnostic IA, distribution des seuils et des modèles.",
    lifespan=cycle_de_vie,
)


# -----------------------------------------------------------------------------
# Sécurité : clé d'API dans l'en-tête X-API-Key (préparation E5)
# -----------------------------------------------------------------------------
def verifier_cle(x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Clé d'API absente ou invalide")


# -----------------------------------------------------------------------------
# IA du Cloud (Jalon 3)
# -----------------------------------------------------------------------------
def charger_modeles():
    global modele_cloud, meta_modeles
    try:
        with open(os.path.join(MODELES_DIR, "modeles.json"), encoding="utf-8") as fh:
            meta_modeles = json.load(fh)
        modele_cloud = joblib.load(os.path.join(MODELES_DIR, meta_modeles["fichiers"]["cloud"]))
        print(f"[CLOUD] Modèle IA chargé : {meta_modeles['fichiers']['cloud']} (version {meta_modeles['version']})")
    except (OSError, KeyError, ValueError) as exc:
        modele_cloud, meta_modeles = None, {}
        print(f"[CLOUD] Aucun modèle IA ({exc}) : lancer ia/entrainer.py")


def vecteur_entrees(m: Dict[str, Any]):
    try:
        rx, ry, rz = float(m["rms_x_g"]), float(m["rms_y_g"]), float(m["rms_z_g"])
        t, i = float(m["temp_c"]), float(m["courant_a"])
    except (KeyError, TypeError, ValueError):
        return None
    b = lambda v: min(max(v, 0.0), 1.0)
    return [b(rx * K_G_VERS_MMS / VIB_MAX_MMS), b(ry * K_G_VERS_MMS / VIB_MAX_MMS),
            b(rz * K_G_VERS_MMS / VIB_MAX_MMS), b((t - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C)),
            b(i / I_PLEINE_ECH_A)]


def predire_cloud(m: Dict[str, Any]):
    x = vecteur_entrees(m)
    if modele_cloud is None or x is None or float(m.get("courant_a") or 0) < 0.5:
        return None
    t0 = time.perf_counter()
    proba = modele_cloud.predict_proba(np.array([x], dtype=np.float32))[0]
    duree_us = (time.perf_counter() - t0) * 1e6
    k = int(np.argmax(proba))
    classes = meta_modeles.get("classes", [])
    return {"classe": classes[k] if k < len(classes) else str(k), "confiance": round(float(proba[k]), 3),
            "inference_us": round(duree_us), "version": meta_modeles.get("version"),
            "probabilites": {c: round(float(p), 3) for c, p in zip(classes, proba)}}


# -----------------------------------------------------------------------------
# Modèles de données
# -----------------------------------------------------------------------------
class MesureFog(BaseModel):
    fog_uid: str = Field(..., description="Identifiant unique attribué par le Fog (idempotence)")
    device: str = Field(..., examples=["pompe01"])
    type: str = Field("telemetrie", examples=["telemetrie", "alerte"])
    ts: Optional[int] = Field(None, description="Horodatage de l'Edge (ms epoch)")
    recu_fog_ms: Optional[int] = None
    lat_edge_fog_ms: Optional[int] = None
    score_brut: Optional[float] = None
    score_sante: Optional[float] = Field(None, ge=0, le=100)
    etat_sante: Optional[str] = None
    tendance_pct_min: Optional[float] = None
    mesure: Dict[str, Any] = Field(..., description="Message JSON complet produit par l'Edge")
    ia_fog: Optional[Dict[str, Any]] = Field(None, description="Diagnostic de la forêt aléatoire du Fog")


class EntreesIA(BaseModel):
    rms_x_g: float = Field(..., ge=0, examples=[0.0])
    rms_y_g: float = Field(..., ge=0, examples=[0.15])
    rms_z_g: float = Field(..., ge=0, examples=[0.0])
    temp_c: float = Field(..., examples=[45.0])
    courant_a: float = Field(..., ge=0, examples=[10.15])


class Seuils(BaseModel):
    vib_avert_mms: float = Field(2.8, gt=0)
    vib_crit_mms: float = Field(4.5, gt=0)
    temp_avert_c: float = 65.0
    temp_crit_c: float = 75.0
    i_min_a: float = Field(3.0, ge=0)
    i_max_avert_a: float = Field(14.0, gt=0)
    i_max_crit_a: float = Field(17.0, gt=0)


# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/mesures", status_code=status.HTTP_201_CREATED, dependencies=[Depends(verifier_cle)])
def recevoir_mesure(m: MesureFog, response: Response):
    recu = maintenant_ms()
    mes = m.mesure
    lat_fog_cloud = recu - m.recu_fog_ms if m.recu_fog_ms else None
    ia_cloud = predire_cloud(mes) if m.type == "telemetrie" else None
    with verrou:
        cur = db.execute(
            """INSERT OR IGNORE INTO mesures
               (fog_uid, device, type, ts, recu_fog_ms, recu_cloud_ms, lat_edge_fog_ms, lat_fog_cloud_ms,
                score_brut, score_sante, etat_sante, tendance_pct_min, etat_edge, defaut,
                vib_vrms_mms, temp_c, courant_a, payload, ia_edge, ia_edge_conf, ia_fog,
                ia_cloud, ia_cloud_conf)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (m.fog_uid, m.device, m.type, m.ts, m.recu_fog_ms, recu, m.lat_edge_fog_ms, lat_fog_cloud,
             m.score_brut, m.score_sante, m.etat_sante, m.tendance_pct_min, mes.get("etat"),
             mes.get("defaut"), mes.get("vib_vrms_mms"), mes.get("temp_c"), mes.get("courant_a"),
             json.dumps(m.model_dump(), ensure_ascii=False), mes.get("ia_classe"), mes.get("ia_conf"),
             (m.ia_fog or {}).get("classe"), None if ia_cloud is None else ia_cloud["classe"],
             None if ia_cloud is None else ia_cloud["confiance"]),
        )
        db.commit()
        if cur.rowcount == 0:                      # déjà reçue (renvoi après coupure)
            response.status_code = status.HTTP_200_OK
            return {"ok": True, "doublon": True, "fog_uid": m.fog_uid}
        nouvel_id = cur.lastrowid
    print(f"[CLOUD] POST /api/mesures id={nouvel_id} {m.device} {m.type} score={m.score_sante} "
          f"({m.etat_sante}) lat Fog->Cloud={lat_fog_cloud} ms | IA Edge={mes.get('ia_classe')} "
          f"Fog={(m.ia_fog or {}).get('classe')} Cloud={None if ia_cloud is None else ia_cloud['classe']}")
    return {"ok": True, "doublon": False, "id": nouvel_id, "recu_cloud_ms": recu, "ia_cloud": ia_cloud}


@app.get("/api/mesures/dernieres")
def dernieres_mesures(
    n: int = Query(10, ge=1, le=500, description="Nombre de mesures"),
    device: Optional[str] = Query(None, description="Filtrer sur un équipement"),
    complet: bool = Query(False, description="Inclure le JSON complet de l'Edge"),
) -> List[Dict[str, Any]]:
    sql = """SELECT id, fog_uid, device, type, ts, recu_fog_ms, recu_cloud_ms, lat_edge_fog_ms,
                    lat_fog_cloud_ms, score_brut, score_sante, etat_sante, tendance_pct_min,
                    etat_edge, defaut, vib_vrms_mms, temp_c, courant_a, ia_edge, ia_edge_conf,
                    ia_fog, ia_cloud, ia_cloud_conf, payload
             FROM mesures"""
    params: list = []
    if device:
        sql += " WHERE device = ?"
        params.append(device)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(n)
    with verrou:
        lignes = db.execute(sql, params).fetchall()
    resultat = []
    for l in lignes:
        d = dict(l)
        payload = json.loads(d.pop("payload"))
        if complet:
            d["mesure"] = payload.get("mesure")
        resultat.append(d)
    return resultat


@app.get("/api/config/{device}")
def lire_config(device: str):
    with verrou:
        l = db.execute("SELECT version, seuils FROM config WHERE device = ?", (device,)).fetchone()
    if l is None:
        return {"device": device, "version": 1, **SEUILS_DEFAUT}
    return {"device": device, "version": l["version"], **json.loads(l["seuils"])}


@app.put("/api/config/{device}", dependencies=[Depends(verifier_cle)])
def modifier_config(device: str, s: Seuils):
    if s.vib_avert_mms >= s.vib_crit_mms or s.temp_avert_c >= s.temp_crit_c or s.i_max_avert_a >= s.i_max_crit_a:
        raise HTTPException(status_code=422, detail="Chaque seuil d'avertissement doit être inférieur au seuil critique")
    with verrou:
        l = db.execute("SELECT version FROM config WHERE device = ?", (device,)).fetchone()
        version = (l["version"] if l else 1) + 1
        db.execute(
            "INSERT INTO config(device, version, seuils, maj_ms) VALUES (?,?,?,?) "
            "ON CONFLICT(device) DO UPDATE SET version = excluded.version, seuils = excluded.seuils, maj_ms = excluded.maj_ms",
            (device, version, json.dumps(s.model_dump()), maintenant_ms()),
        )
        db.commit()
    print(f"[CLOUD] Nouveaux seuils v{version} pour {device} : {s.model_dump()}")
    return {"device": device, "version": version, **s.model_dump()}


@app.post("/api/predict", dependencies=[Depends(verifier_cle)])
def predire(e: EntreesIA):
    """Diagnostic par le modèle du Cloud (utilisé pour le scénario « tout Cloud »)."""
    res = predire_cloud(e.model_dump())
    if res is None:
        raise HTTPException(status_code=503, detail="Modèle IA indisponible ou pompe à l'arrêt")
    return res


@app.get("/api/modeles/meta")
def modeles_meta():
    if not meta_modeles:
        raise HTTPException(status_code=404, detail="Aucun modèle : lancer ia/entrainer.py")
    return meta_modeles


@app.get("/api/modeles/fichier/{cible}", dependencies=[Depends(verifier_cle)])
def modele_fichier(cible: str):
    nom = meta_modeles.get("fichiers", {}).get(cible)
    if cible not in ("fog", "cloud") or not nom:
        raise HTTPException(status_code=404, detail="Modèle inconnu")
    return FileResponse(os.path.join(MODELES_DIR, nom), media_type="application/octet-stream", filename=nom)


@app.get("/dashboard", response_class=HTMLResponse)
def tableau_de_bord():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html"), encoding="utf-8") as fh:
        return fh.read()


@app.get("/api/sante")
def sante_service():
    with verrou:
        total = db.execute("SELECT COUNT(*) FROM mesures").fetchone()[0]
        derniere = db.execute("SELECT MAX(recu_cloud_ms) FROM mesures").fetchone()[0]
    return {"statut": "ok", "nb_mesures": total, "derniere_reception_ms": derniere, "version": app.version,
            "modele_ia": meta_modeles.get("version")}
