#!/usr/bin/env python3
# =============================================================================
#  Projet  : Maintenance prédictive d'une pompe industrielle (AIoT Edge-Fog-Cloud)
#  Fichier : 02_Code_Source/cloud/app.py                         Jalon 2
#  Rôle    : API REST du Cloud (FastAPI + SQLite)
#    POST /api/mesures              reçoit et historise les mesures du Fog
#    GET  /api/mesures/dernieres    consulte les N dernières mesures
#    GET  /api/config/{device}      seuils courants (flux descendant vers le Fog/Edge)
#    PUT  /api/config/{device}      modifie les seuils (nouvelle version)
#    GET  /api/sante                état du service (supervision)
#  Lancement : uvicorn app:app --host 0.0.0.0 --port 8000
#  Documentation interactive : http://localhost:8000/docs
# =============================================================================
import json
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

DB_PATH = os.getenv("CLOUD_DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cloud.db"))
API_KEY = os.getenv("CLOUD_API_KEY", "")     # vide = pas d'authentification (développement)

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
    payload          TEXT NOT NULL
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


def maintenant_ms() -> int:
    return int(time.time() * 1000)


@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    global db
    db = sqlite3.connect(DB_PATH, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL;")
    db.executescript(SCHEMA)
    db.commit()
    print(f"[CLOUD] Base SQLite : {DB_PATH} | authentification API : {'activée' if API_KEY else 'désactivée'}")
    yield
    db.close()


app = FastAPI(
    title="API Cloud - Maintenance prédictive pompe (M2 I2A UMBB)",
    version="1.0.0-J2",
    description="Historisation centralisée des mesures du Fog et distribution des seuils.",
    lifespan=cycle_de_vie,
)


# -----------------------------------------------------------------------------
# Sécurité : clé d'API dans l'en-tête X-API-Key (préparation E5)
# -----------------------------------------------------------------------------
def verifier_cle(x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Clé d'API absente ou invalide")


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
    with verrou:
        cur = db.execute(
            """INSERT OR IGNORE INTO mesures
               (fog_uid, device, type, ts, recu_fog_ms, recu_cloud_ms, lat_edge_fog_ms, lat_fog_cloud_ms,
                score_brut, score_sante, etat_sante, tendance_pct_min, etat_edge, defaut,
                vib_vrms_mms, temp_c, courant_a, payload)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (m.fog_uid, m.device, m.type, m.ts, m.recu_fog_ms, recu, m.lat_edge_fog_ms, lat_fog_cloud,
             m.score_brut, m.score_sante, m.etat_sante, m.tendance_pct_min, mes.get("etat"),
             mes.get("defaut"), mes.get("vib_vrms_mms"), mes.get("temp_c"), mes.get("courant_a"),
             json.dumps(m.model_dump(), ensure_ascii=False)),
        )
        db.commit()
        if cur.rowcount == 0:                      # déjà reçue (renvoi après coupure)
            response.status_code = status.HTTP_200_OK
            return {"ok": True, "doublon": True, "fog_uid": m.fog_uid}
        nouvel_id = cur.lastrowid
    print(f"[CLOUD] POST /api/mesures id={nouvel_id} {m.device} {m.type} score={m.score_sante} "
          f"({m.etat_sante}) lat Fog->Cloud={lat_fog_cloud} ms")
    return {"ok": True, "doublon": False, "id": nouvel_id, "recu_cloud_ms": recu}


@app.get("/api/mesures/dernieres")
def dernieres_mesures(
    n: int = Query(10, ge=1, le=500, description="Nombre de mesures"),
    device: Optional[str] = Query(None, description="Filtrer sur un équipement"),
    complet: bool = Query(False, description="Inclure le JSON complet de l'Edge"),
) -> List[Dict[str, Any]]:
    sql = """SELECT id, fog_uid, device, type, ts, recu_fog_ms, recu_cloud_ms, lat_edge_fog_ms,
                    lat_fog_cloud_ms, score_brut, score_sante, etat_sante, tendance_pct_min,
                    etat_edge, defaut, vib_vrms_mms, temp_c, courant_a, payload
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


@app.get("/api/sante")
def sante_service():
    with verrou:
        total = db.execute("SELECT COUNT(*) FROM mesures").fetchone()[0]
        derniere = db.execute("SELECT MAX(recu_cloud_ms) FROM mesures").fetchone()[0]
    return {"statut": "ok", "nb_mesures": total, "derniere_reception_ms": derniere, "version": app.version}
