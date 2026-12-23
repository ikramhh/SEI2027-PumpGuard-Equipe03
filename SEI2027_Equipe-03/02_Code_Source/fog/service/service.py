#!/usr/bin/env python3
# =============================================================================
#  Projet  : Maintenance prédictive d'une pompe industrielle (AIoT Edge-Fog-Cloud)
#  Fichier : 02_Code_Source/fog/service/service.py               Jalon 3
#  Rôle    : service Python du Fog
#    1. s'abonne (broker Mosquitto local, authentifié) aux topics de l'Edge ;
#    2. calcule un score de santé 0-100 % par fusion des 3 capteurs ;
#    3. stocke chaque mesure dans une base tampon SQLite locale ;
#    4. transmet les mesures au Cloud par HTTP POST (store-and-forward :
#       en cas de coupure, les mesures restent en tampon et sont renvoyées) ;
#    5. publie le score sur m2i2a/<equipe>/fog/<device>/sante ;
#    6. flux descendant : récupère les seuils sur le Cloud et les publie
#       (message retenu) sur m2i2a/<equipe>/fog/<device>/config pour l'Edge ;
#    7. Jalon 3 : diagnostic IA sur le Fog (forêt aléatoire, modeles/rf_fog.joblib)
#       pour chaque télémétrie, et mise à jour du modèle depuis le Cloud
#       (flux descendant des modèles : GET /api/modeles/meta puis /fichier/fog).
# =============================================================================
import json
import logging
import math
import os
import signal
import sqlite3
import sys
import threading
import time
from collections import deque

import joblib
import numpy as np
import paho.mqtt.client as mqtt
import requests

# -----------------------------------------------------------------------------
# Configuration (variables d'environnement, voir .env.example)
# -----------------------------------------------------------------------------
TEAM_ID = os.getenv("TEAM_ID", "equipe03")
DEVICE_ID = os.getenv("DEVICE_ID", "pompe01")
MQTT_HOST = os.getenv("MQTT_HOST", "mosquitto")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USER = os.getenv("MQTT_FOG_USER", "fog")
MQTT_PASSWORD = os.getenv("MQTT_FOG_PASSWORD", "")
CLOUD_URL = os.getenv("CLOUD_URL", "http://host.docker.internal:8000").rstrip("/")
CLOUD_API_KEY = os.getenv("CLOUD_API_KEY", "")
DB_PATH = os.getenv("DB_PATH", "/data/fog_buffer.db")
SYNC_PERIODE_S = float(os.getenv("SYNC_PERIODE_S", "2"))
CONFIG_PERIODE_S = float(os.getenv("CONFIG_PERIODE_S", "30"))
RETENTION_H = float(os.getenv("RETENTION_H", "24"))
MODELES_IMAGE = os.getenv("MODELES_IMAGE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeles"))
MODELES_DATA = os.getenv("MODELES_DATA", os.path.join(os.path.dirname(DB_PATH) or ".", "modeles"))
MODELE_PERIODE_S = float(os.getenv("MODELE_PERIODE_S", "300"))

TOPIC_EDGE = f"m2i2a/{TEAM_ID}/edge/{DEVICE_ID}/#"          # télémétrie + /alerte + /statut
TOPIC_SANTE = f"m2i2a/{TEAM_ID}/fog/{DEVICE_ID}/sante"
TOPIC_CONFIG = f"m2i2a/{TEAM_ID}/fog/{DEVICE_ID}/config"

# Paramètres du score de santé (zones ISO 10816-3 groupe 2 pour la vibration)
I_NOMINAL_A = 10.0
I_ARRET_A = 0.5
POIDS = {"vib": 0.5, "temp": 0.3, "courant": 0.2}
BORNES = {                       # (valeur "bonne" -> sous-score 1, valeur "mauvaise" -> 0)
    "vib": (1.4, 4.5),           # mm/s RMS : limite zone A ... début zone D
    "temp": (50.0, 75.0),        # °C palier
    "courant": (0.10, 0.70),     # écart relatif |I - In| / In
}
MARGE_PIRE = 0.40                # plafond : score <= pire sous-score + 40 points
BETA_LISSAGE = 0.30              # lissage exponentiel du score
PLAFOND_CRITIQUE_EDGE = 29.0     # si l'Edge déclare CRITIQUE, le score ne dépasse pas 29

# Normalisation des entrées des modèles IA (identique au firmware et au jeu de données)
K_G_VERS_MMS = 9.80665 * 1000.0 / (2.0 * math.pi * 24.75)
VIB_MAX_MMS, TEMP_MIN_C, TEMP_MAX_C, I_PLEINE_ECH_A = 11.2, 20.0, 80.0, 20.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [FOG] %(levelname)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("fog")
arret = threading.Event()


# -----------------------------------------------------------------------------
# Base tampon SQLite
# -----------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS mesures (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    uid           TEXT UNIQUE NOT NULL,      -- identifiant idempotent (device-ts-uptime-seq-type)
    device        TEXT NOT NULL,
    type          TEXT NOT NULL,             -- telemetrie | alerte
    ts_edge       INTEGER,                   -- horodatage de l'Edge (ms)
    recu_fog_ms   INTEGER NOT NULL,          -- réception par le Fog (ms epoch)
    lat_edge_fog_ms INTEGER,                 -- latence Edge -> Fog si l'Edge est synchronisé NTP
    score_brut    REAL,
    score_sante   REAL,
    etat_sante    TEXT,
    tendance_pct_min REAL,
    payload       TEXT NOT NULL,             -- JSON complet reçu de l'Edge
    ia_fog        TEXT,                      -- diagnostic de la forêt aléatoire (JSON)
    synced        INTEGER NOT NULL DEFAULT 0,
    tentatives    INTEGER NOT NULL DEFAULT 0,
    synced_ms     INTEGER
);
CREATE INDEX IF NOT EXISTS idx_mesures_synced ON mesures(synced, id);
"""


def ouvrir_db() -> sqlite3.Connection:
    """Une connexion par thread (sqlite3 n'est pas partageable entre threads)."""
    dossier = os.path.dirname(DB_PATH)
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    cx = sqlite3.connect(DB_PATH, timeout=10)
    cx.execute("PRAGMA journal_mode=WAL;")      # lectures et écritures concurrentes
    cx.execute("PRAGMA synchronous=NORMAL;")
    cx.executescript(SCHEMA)
    try:                                         # base créée au Jalon 2 : ajout de la colonne IA
        cx.execute("ALTER TABLE mesures ADD COLUMN ia_fog TEXT")
    except sqlite3.OperationalError:
        pass
    return cx


def maintenant_ms() -> int:
    return int(time.time() * 1000)


# -----------------------------------------------------------------------------
# Score de santé par fusion multi-capteurs
# -----------------------------------------------------------------------------
def sous_score(x, bon, mauvais):
    """Interpolation linéaire : 1 si x <= bon, 0 si x >= mauvais."""
    if x is None:
        return None
    if x <= bon:
        return 1.0
    if x >= mauvais:
        return 0.0
    return 1.0 - (x - bon) / (mauvais - bon)


class CalculateurSante:
    """Score H = 100 x min( somme(w_i.s_i)/somme(w_i) , min_i(s_i) + 0,40 ).
    Lissage asymétrique : baisse immédiate, remontée filtrée (EMA, beta = 0,3)."""

    def __init__(self):
        self.score_lisse = None
        self.historique = deque(maxlen=60)       # (t_min, score) pour la tendance

    def calculer(self, m: dict, mise_a_jour: bool = True) -> dict:
        vib = m.get("vib_vrms_mms")
        temp = m.get("temp_c")
        courant = m.get("courant_a")
        pompe_arretee = courant is not None and courant < I_ARRET_A

        s = {
            "vib": None if pompe_arretee else sous_score(vib, *BORNES["vib"]),
            "temp": sous_score(temp, *BORNES["temp"]),
            "courant": None if (courant is None or pompe_arretee)
            else sous_score(abs(courant - I_NOMINAL_A) / I_NOMINAL_A, *BORNES["courant"]),
        }
        dispo = {k: v for k, v in s.items() if v is not None}
        if not dispo:
            brut = None
        else:
            moyenne = sum(POIDS[k] * v for k, v in dispo.items()) / sum(POIDS[k] for k in dispo)
            brut = 100.0 * min(moyenne, min(dispo.values()) + MARGE_PIRE)
            if m.get("etat") == 2:
                brut = min(brut, PLAFOND_CRITIQUE_EDGE)

        if brut is None:
            score = self.score_lisse
        elif self.score_lisse is None or brut < self.score_lisse:
            score = brut                       # attaque rapide : une dégradation est signalée tout de suite
        elif not mise_a_jour:
            score = self.score_lisse
        else:                                  # relâchement lent : la remontée est lissée
            score = BETA_LISSAGE * brut + (1.0 - BETA_LISSAGE) * self.score_lisse

        if mise_a_jour and score is not None:
            self.score_lisse = score
            self.historique.append((time.time() / 60.0, score))

        if pompe_arretee:
            etat = "ARRET"
        elif score is None:
            etat = "INCONNU"
        elif m.get("etat") == 2 or score < 30:
            etat = "CRITIQUE"
        elif score < 60:
            etat = "DEGRADE"
        elif score < 85:
            etat = "SURVEILLER"
        else:
            etat = "BON"

        return {
            "score_brut": None if brut is None else round(brut, 1),
            "score_sante": None if score is None else round(score, 1),
            "etat_sante": etat,
            "tendance_pct_min": self.tendance(),
            "sous_scores": {k: (None if v is None else round(v, 3)) for k, v in s.items()},
        }

    def tendance(self):
        """Pente (moindres carrés) du score sur les 60 derniers points, en %/min."""
        n = len(self.historique)
        if n < 10 or self.historique[-1][0] - self.historique[0][0] < 0.5:
            return None                        # au moins 10 points sur 30 s
        xs = [p[0] for p in self.historique]
        ys = [p[1] for p in self.historique]
        mx, my = sum(xs) / n, sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        if den == 0:
            return None
        return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, 3)


calculateur = CalculateurSante()


# -----------------------------------------------------------------------------
# Diagnostic IA sur le Fog (Jalon 3) : forêt aléatoire entraînée sur le Cloud
# -----------------------------------------------------------------------------
def vecteur_entrees(m: dict):
    """Entrées normalisées [f_vib_x, f_vib_y, f_vib_z, f_temp, f_courant] ;
    None si la télémétrie ne contient pas les RMS par axe (firmware Jalon 2)."""
    try:
        rx, ry, rz = float(m["rms_x_g"]), float(m["rms_y_g"]), float(m["rms_z_g"])
        t, i = float(m["temp_c"]), float(m["courant_a"])
    except (KeyError, TypeError, ValueError):
        return None
    b = lambda v: min(max(v, 0.0), 1.0)
    return [b(rx * K_G_VERS_MMS / VIB_MAX_MMS), b(ry * K_G_VERS_MMS / VIB_MAX_MMS),
            b(rz * K_G_VERS_MMS / VIB_MAX_MMS), b((t - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C)),
            b(i / I_PLEINE_ECH_A)]


class ModeleFog:
    """Charge le modèle le plus récent : /data/modeles (téléchargé du Cloud) sinon
    celui livré dans l'image Docker (modeles/)."""

    def __init__(self):
        self.verrou = threading.Lock()
        self.modele, self.meta = None, {}
        self.charger()

    def charger(self):
        for dossier in (MODELES_DATA, MODELES_IMAGE):
            chemin = os.path.join(dossier, "rf_fog.joblib")
            if os.path.exists(chemin):
                try:
                    modele = joblib.load(chemin)
                    with open(os.path.join(dossier, "modeles.json"), encoding="utf-8") as fh:
                        meta = json.load(fh)
                except Exception as exc:            # fichier corrompu : on essaie le suivant
                    log.error("Modèle IA illisible dans %s : %s", dossier, exc)
                    continue
                with self.verrou:
                    self.modele, self.meta = modele, meta
                log.info("Modèle IA du Fog chargé : %s (version %s)", chemin, meta.get("version"))
                return True
        log.warning("Aucun modèle IA trouvé : diagnostic du Fog désactivé")
        return False

    @property
    def version(self):
        return self.meta.get("version")

    def predire(self, m: dict):
        x = vecteur_entrees(m)
        if x is None or (m.get("courant_a") or 0) < I_ARRET_A:
            return None
        with self.verrou:
            if self.modele is None:
                return None
            t0 = time.perf_counter()
            proba = self.modele.predict_proba(np.array([x], dtype=np.float32))[0]
            duree_us = (time.perf_counter() - t0) * 1e6
            classes = self.meta.get("classes", [])
        k = int(np.argmax(proba))
        return {"classe": classes[k] if k < len(classes) else str(k), "confiance": round(float(proba[k]), 3),
                "inference_us": round(duree_us), "version": self.version}


modele_fog = None


# -----------------------------------------------------------------------------
# MQTT : réception des messages de l'Edge
# -----------------------------------------------------------------------------
db_mqtt = None          # connexion SQLite du thread MQTT


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        log.error("Connexion MQTT refusée par %s:%s : %s (vérifier .env / passwd)", MQTT_HOST, MQTT_PORT, reason_code)
        return
    log.info("Connecté au broker local %s:%s en tant que '%s'", MQTT_HOST, MQTT_PORT, MQTT_USER)
    client.subscribe(TOPIC_EDGE, qos=1)
    log.info("Abonné à %s (QoS 1)", TOPIC_EDGE)


def on_disconnect(client, userdata, flags, reason_code, properties):
    if not arret.is_set():
        log.warning("Déconnecté du broker (%s), reconnexion automatique...", reason_code)


def on_message(client, userdata, msg):
    global db_mqtt
    recu = maintenant_ms()
    try:
        data = json.loads(msg.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        log.warning("Message ignoré sur %s (JSON invalide : %s)", msg.topic, exc)
        return

    if msg.topic.endswith("/statut"):
        log.info("Statut de l'Edge : %s", data)
        return

    type_msg = data.get("type", "alerte" if msg.topic.endswith("/alerte") else "telemetrie")
    est_telemetrie = type_msg == "telemetrie"
    sante = calculateur.calculer(data, mise_a_jour=est_telemetrie)
    ia_fog = modele_fog.predire(data) if (est_telemetrie and modele_fog) else None

    ts_edge = data.get("ts")
    lat = recu - ts_edge if (data.get("ts_src") == "ntp" and isinstance(ts_edge, int)) else None
    uid = f"{data.get('device', DEVICE_ID)}-{ts_edge}-{data.get('uptime_ms', 0)}-{data.get('seq', 0)}-{type_msg}"

    if db_mqtt is None:
        db_mqtt = ouvrir_db()
    db_mqtt.execute(
        """INSERT OR IGNORE INTO mesures
           (uid, device, type, ts_edge, recu_fog_ms, lat_edge_fog_ms, score_brut, score_sante,
            etat_sante, tendance_pct_min, payload, ia_fog)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (uid, data.get("device", DEVICE_ID), type_msg, ts_edge, recu, lat,
         sante["score_brut"], sante["score_sante"], sante["etat_sante"],
         sante["tendance_pct_min"], json.dumps(data, ensure_ascii=False),
         None if ia_fog is None else json.dumps(ia_fog)),
    )
    db_mqtt.commit()

    resultat = {
        "ts": recu,
        "device": data.get("device", DEVICE_ID),
        "seq_edge": data.get("seq"),
        "type": type_msg,
        **sante,
        "lat_edge_fog_ms": lat,
        "ia_edge": data.get("ia_classe"),
        "ia_fog": ia_fog,
    }
    client.publish(TOPIC_SANTE, json.dumps(resultat), qos=0, retain=True)

    if est_telemetrie:
        log.info("seq=%s vib=%s mm/s T=%s C I=%s A etat_edge=%s -> score=%s %% (%s) tendance=%s %%/min lat=%s ms"
                 " | IA Edge=%s (%s) IA Fog=%s",
                 data.get("seq"), data.get("vib_vrms_mms"), data.get("temp_c"), data.get("courant_a"),
                 data.get("etat_txt"), sante["score_sante"], sante["etat_sante"],
                 sante["tendance_pct_min"], lat, data.get("ia_classe"), data.get("ia_conf"),
                 None if ia_fog is None else f"{ia_fog['classe']} ({ia_fog['confiance']}, {ia_fog['inference_us']} us)")
    else:
        log.warning("ALERTE EDGE seq=%s defaut=%s etat=%s latence capteur->LED=%s us -> score=%s %% (%s)",
                    data.get("seq"), data.get("defaut"), data.get("etat_txt"),
                    data.get("lat_alerte_us"), sante["score_sante"], sante["etat_sante"])


# -----------------------------------------------------------------------------
# Transfert vers le Cloud (store-and-forward)
# -----------------------------------------------------------------------------
def entetes_http():
    h = {"Content-Type": "application/json"}
    if CLOUD_API_KEY:
        h["X-API-Key"] = CLOUD_API_KEY
    return h


def boucle_synchro():
    db = ouvrir_db()
    session = requests.Session()
    attente = SYNC_PERIODE_S
    cloud_ok = None
    dernier_menage = 0.0
    while not arret.is_set():
        lignes = db.execute(
            """SELECT id, uid, device, type, ts_edge, recu_fog_ms, lat_edge_fog_ms, score_brut,
                      score_sante, etat_sante, tendance_pct_min, payload, ia_fog
               FROM mesures WHERE synced = 0 ORDER BY id LIMIT 50"""
        ).fetchall()
        envoyes = 0
        for (id_, uid, device, type_msg, ts_edge, recu, lat, brut, score, etat, tend, payload, ia) in lignes:
            corps = {
                "fog_uid": uid,
                "device": device,
                "type": type_msg,
                "ts": ts_edge,
                "recu_fog_ms": recu,
                "lat_edge_fog_ms": lat,
                "score_brut": brut,
                "score_sante": score,
                "etat_sante": etat,
                "tendance_pct_min": tend,
                "mesure": json.loads(payload),
                "ia_fog": None if ia is None else json.loads(ia),
            }
            try:
                r = session.post(f"{CLOUD_URL}/api/mesures", json=corps, headers=entetes_http(), timeout=5)
                if r.status_code in (200, 201):
                    db.execute("UPDATE mesures SET synced = 1, synced_ms = ? WHERE id = ?", (maintenant_ms(), id_))
                    envoyes += 1
                else:
                    db.execute("UPDATE mesures SET tentatives = tentatives + 1 WHERE id = ?", (id_,))
                    log.error("Cloud a refusé %s : HTTP %s %s", uid, r.status_code, r.text[:200])
                    raise requests.RequestException(f"HTTP {r.status_code}")
            except requests.RequestException as exc:
                db.commit()
                en_attente = db.execute("SELECT COUNT(*) FROM mesures WHERE synced = 0").fetchone()[0]
                if cloud_ok is not False:
                    log.warning("Cloud injoignable (%s) : %d mesure(s) conservée(s) dans le tampon SQLite", exc, en_attente)
                cloud_ok = False
                attente = min(attente * 2, 60.0)          # recul exponentiel
                break
        else:
            if cloud_ok is False and lignes:
                log.info("Cloud de nouveau joignable : reprise de l'envoi du tampon")
            if lignes:
                cloud_ok = True
            attente = SYNC_PERIODE_S
        db.commit()
        if envoyes:
            log.info("HTTP POST %s/api/mesures : %d mesure(s) transmise(s) au Cloud", CLOUD_URL, envoyes)

        # Ménage : suppression des mesures déjà transmises plus vieilles que RETENTION_H
        if time.time() - dernier_menage > 600:
            limite = maintenant_ms() - int(RETENTION_H * 3600 * 1000)
            n = db.execute("DELETE FROM mesures WHERE synced = 1 AND synced_ms < ?", (limite,)).rowcount
            db.commit()
            dernier_menage = time.time()
            if n:
                log.info("Rétention : %d mesure(s) synchronisée(s) supprimée(s) du tampon", n)
        arret.wait(attente)


# -----------------------------------------------------------------------------
# Flux descendant : seuils Cloud -> Fog -> Edge
# -----------------------------------------------------------------------------
def boucle_config(client: mqtt.Client):
    session = requests.Session()
    version_publiee = None
    while not arret.is_set():
        try:
            r = session.get(f"{CLOUD_URL}/api/config/{DEVICE_ID}", headers=entetes_http(), timeout=5)
            if r.status_code == 200:
                cfg = r.json()
                if cfg.get("version") != version_publiee and client.is_connected():
                    client.publish(TOPIC_CONFIG, json.dumps(cfg), qos=1, retain=True)
                    version_publiee = cfg.get("version")
                    log.info("Seuils v%s publiés (retenus) sur %s : %s", version_publiee, TOPIC_CONFIG, cfg)
        except (requests.RequestException, ValueError) as exc:
            log.debug("Configuration Cloud indisponible : %s", exc)
        arret.wait(CONFIG_PERIODE_S)


# -----------------------------------------------------------------------------
# Flux descendant des modèles (Jalon 3) : Cloud -> Fog
# -----------------------------------------------------------------------------
def boucle_modele():
    session = requests.Session()
    while not arret.wait(10 if modele_fog.version is None else MODELE_PERIODE_S):
        try:
            r = session.get(f"{CLOUD_URL}/api/modeles/meta", headers=entetes_http(), timeout=5)
            if r.status_code != 200:
                continue
            meta = r.json()
            if meta.get("version") == modele_fog.version:
                continue
            f = session.get(f"{CLOUD_URL}/api/modeles/fichier/fog", headers=entetes_http(), timeout=30)
            if f.status_code != 200:
                log.warning("Téléchargement du modèle refusé : HTTP %s", f.status_code)
                continue
            os.makedirs(MODELES_DATA, exist_ok=True)
            temporaire = os.path.join(MODELES_DATA, "rf_fog.joblib.tmp")
            with open(temporaire, "wb") as fh:
                fh.write(f.content)
            os.replace(temporaire, os.path.join(MODELES_DATA, "rf_fog.joblib"))
            with open(os.path.join(MODELES_DATA, "modeles.json"), "w", encoding="utf-8") as fh:
                json.dump(meta, fh, ensure_ascii=False, indent=2)
            log.info("Nouveau modèle reçu du Cloud : version %s (%d o)", meta.get("version"), len(f.content))
            modele_fog.charger()
        except (requests.RequestException, ValueError, OSError) as exc:
            log.debug("Mise à jour du modèle impossible : %s", exc)


# -----------------------------------------------------------------------------
# Programme principal
# -----------------------------------------------------------------------------
def main():
    log.info("Démarrage du service Fog : équipe=%s device=%s cloud=%s base=%s", TEAM_ID, DEVICE_ID, CLOUD_URL, DB_PATH)
    if not MQTT_PASSWORD:
        log.error("MQTT_FOG_PASSWORD vide : renseigner le fichier .env")
        sys.exit(1)
    ouvrir_db().close()
    global modele_fog
    modele_fog = ModeleFog()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"fog-service-{TEAM_ID}-{DEVICE_ID}")
    client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    client.reconnect_delay_set(min_delay=1, max_delay=30)

    threading.Thread(target=boucle_synchro, name="synchro-cloud", daemon=True).start()
    threading.Thread(target=boucle_config, args=(client,), name="config-cloud", daemon=True).start()
    threading.Thread(target=boucle_modele, name="modele-cloud", daemon=True).start()

    def stop(*_):
        log.info("Arrêt demandé")
        arret.set()
        client.disconnect()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    client.connect_async(MQTT_HOST, MQTT_PORT, keepalive=30)
    client.loop_forever(retry_first_connection=True)


if __name__ == "__main__":
    main()
