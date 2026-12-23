#!/usr/bin/env python3
# =============================================================================
#  02_Code_Source/fog/tools/edge_emulator.py      (option E de l'annexe F.4)
#  Nœud Edge émulé en Python : publie le MÊME format JSON que l'ESP32 Wokwi,
#  directement sur le Mosquitto local authentifié (compte "edge").
#  Sert aux tests de sécurité (ACL), de coupure et d'injection d'anomalies.
#  Il COMPLÈTE le nœud Wokwi, il ne le remplace pas.
#  Jalon 3 : publie aussi les RMS par axe (rms_x_g, rms_y_g, rms_z_g), entrées
#  des modèles IA du Fog et du Cloud (l'émulateur n'exécute pas le TinyML).
#
#  Usage :
#    pip install paho-mqtt
#    python edge_emulator.py --password <MQTT_EDGE_PASSWORD> --mode normal
#    python edge_emulator.py --password ... --mode balourd --duree 60
#  Modes : normal | balourd | desalignement | surchauffe | cavitation | degradation
# =============================================================================
import argparse
import json
import math
import random
import time

import paho.mqtt.client as mqtt

K_G_VERS_MMS = 9.80665 * 1000 / (2 * math.pi * 24.75)     # identique au firmware (~63,1)


def generer(mode: str, t: float):
    """Retourne (vrms_mms, temp_c, courant_a, axe_dominant) pour le mode demandé."""
    bruit = random.gauss
    if mode == "normal":
        return abs(bruit(1.0, 0.15)), bruit(45, 0.3), bruit(10, 0.2), "y"
    if mode == "balourd":
        return abs(bruit(5.5, 0.4)), bruit(50, 0.3), bruit(10.5, 0.2), "y"
    if mode == "desalignement":
        return abs(bruit(3.6, 0.3)), bruit(52, 0.3), bruit(11.0, 0.2), "x"
    if mode == "surchauffe":
        return abs(bruit(1.6, 0.2)), min(79.0, 45 + 1.0 * t), bruit(10.5, 0.2), "y"
    if mode == "cavitation":
        return abs(bruit(3.5, 0.8)), bruit(47, 0.3), bruit(7.0, 1.0), "z"
    if mode == "degradation":                                # dérive lente : utile pour la tendance
        return 1.0 + 0.05 * t + abs(bruit(0, 0.1)), 45 + 0.2 * t, bruit(10 + 0.02 * t, 0.2), "y"
    raise ValueError(mode)


def main():
    p = argparse.ArgumentParser(description="Nœud Edge émulé (même format que l'ESP32)")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--user", default="edge")
    p.add_argument("--password", required=True)
    p.add_argument("--team", default="equipe03")
    p.add_argument("--device", default="pompe01")
    p.add_argument("--mode", default="normal",
                   choices=["normal", "balourd", "desalignement", "surchauffe", "cavitation", "degradation"])
    p.add_argument("--periode", type=float, default=1.0, help="secondes entre deux messages")
    p.add_argument("--duree", type=float, default=0, help="durée en s (0 = infini)")
    a = p.parse_args()

    topic = f"m2i2a/{a.team}/edge/{a.device}"
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"emulateur-{a.team}-{a.device}")
    c.username_pw_set(a.user, a.password)
    c.on_message = lambda cl, u, m: print(f"<- seuils reçus sur {m.topic} : {m.payload.decode()}")
    c.connect(a.host, a.port, 30)
    c.subscribe(f"m2i2a/{a.team}/fog/{a.device}/config", qos=1)
    c.loop_start()

    debut, seq = time.time(), 0
    try:
        while a.duree == 0 or time.time() - debut < a.duree:
            t = time.time() - debut
            vrms, temp, courant, axe = generer(a.mode, t)
            rms_g = vrms / K_G_VERS_MMS
            if a.mode == "cavitation":                       # large bande : 3 axes excités
                rx, ry, rz = rms_g * 0.6, rms_g * 0.55, rms_g * 0.58
            else:                                            # axe dominant + axes secondaires
                part = {k: (0.92 if k == axe else 0.28) for k in "xyz"}
                rx, ry, rz = rms_g * part["x"], rms_g * part["y"], rms_g * part["z"]
            etat = 2 if (vrms >= 4.5 or temp >= 75 or courant >= 17) else \
                1 if (vrms >= 2.8 or temp >= 65 or courant >= 14 or 0.5 < courant < 3) else 0
            msg = {
                "ts": int(time.time() * 1000), "ts_src": "ntp", "uptime_ms": int(t * 1000), "seq": seq,
                "equipe": a.team, "device": a.device, "fw": "emulateur-1.1", "type": "telemetrie",
                "vib_rms_g": round(rms_g, 4), "vib_pic_g": round(rms_g * 1.45, 4), "vib_crete": 1.45,
                "vib_vrms_mms": round(vrms, 2), "vib_inst_mms": round(vrms, 2),
                "ax_g": round(rms_g if axe == "x" else 0.0, 3), "ay_g": round(rms_g if axe == "y" else 0.0, 3),
                "az_g": round(1.0 + (rms_g if axe == "z" else 0.0), 3),
                "rms_x_g": round(rx, 4), "rms_y_g": round(ry, 4), "rms_z_g": round(rz, 4),
                "temp_c": round(temp, 1), "hum_pct": 40.0, "courant_a": round(courant, 2),
                "n_vib": round(min(vrms / 11.2, 1), 3), "n_temp": round(min(max((temp - 20) / 60, 0), 1), 3),
                "n_courant": round(min(courant / 20, 1), 3),
                "etat": etat, "etat_txt": ["NORMAL", "AVERTISSEMENT", "CRITIQUE"][etat],
                "defaut": a.mode if etat else "aucun", "lat_alerte_us": 0, "pertes": 0,
                "err_i2c": 0, "heap": 0, "v_seuils": 1,
                "ia_classe": None, "ia_conf": None, "ia_us": 0, "ia_v": None,
            }
            info = c.publish(topic, json.dumps(msg), qos=0)
            print(f"-> {topic} seq={seq} vib={msg['vib_vrms_mms']} mm/s T={msg['temp_c']} C "
                  f"I={msg['courant_a']} A etat={msg['etat_txt']} (rc={info.rc})")
            seq += 1
            time.sleep(a.periode)
    except KeyboardInterrupt:
        pass
    finally:
        c.loop_stop()
        c.disconnect()


if __name__ == "__main__":
    main()
