# Sécurité du broker Mosquitto (préparation de l'exigence E5)

Fichier : `02_Code_Source/fog/SECURITE_MOSQUITTO.md` — Jalon 2

## 1. Ce qui est déjà en place au Jalon 2

| Mesure | Où | Effet |
| --- | --- | --- |
| Accès anonyme interdit | `mosquitto.conf` : `allow_anonymous false` | Un client sans identifiant est refusé (`Connection Refused: not authorised`). |
| Mots de passe hachés | `mosquitto/config/passwd` généré par `init_mosquitto.sh` | Mots de passe stockés en PBKDF2-SHA512, jamais en clair. Fichier exclu de Git. |
| Contrôle d'accès par compte (ACL) | `acl.template` → `acl` | Moindre privilège : `edge` n'écrit que dans `edge/#`, `nodered` et `admin` ne font que lire, `fog` lit `edge/#` et écrit dans `fog/#`. |
| Secrets hors du code | `.env` (exclu de Git), `.env.example` versionné | Aucun mot de passe dans le dépôt, le ZIP ou le projet Wokwi public. |
| Clé d'API Cloud | en-tête `X-API-Key` vérifié par `app.py` | `POST /api/mesures` et `PUT /api/config` refusés (HTTP 401) sans la bonne clé. |
| Topics préfixés | `m2i2a/equipe03/...` | Pas de collision avec les autres équipes sur le broker public. |

## 2. Comptes MQTT

| Compte | Usage | Droits (ACL) |
| --- | --- | --- |
| `fog` | service Python du Fog | lecture `m2i2a/equipe03/edge/#`, lecture/écriture `m2i2a/equipe03/fog/#` |
| `nodered` | tableau de bord local | lecture `m2i2a/equipe03/#` |
| `edge` | nœud émulé en Python (option E) | écriture `m2i2a/equipe03/edge/#`, lecture `.../fog/pompe01/config` |
| `admin` | preuves `mosquitto_sub -v` | lecture `m2i2a/equipe03/#` et `$SYS/#` |

Les messages arrivant par le pont (bridge) depuis `broker.emqx.io` sont injectés par le broker lui-même : ils ne sont pas soumis aux ACL des comptes ci-dessus.

## 3. Créer ou changer un mot de passe

```bash
cd 02_Code_Source/fog
nano .env                       # modifier MQTT_xxx_PASSWORD
./init_mosquitto.sh             # régénère passwd (haché) et acl
docker compose restart mosquitto
```

Ajouter un compte à la main (exemple : un second nœud Edge) :

```bash
docker exec -it fog-mosquitto mosquitto_passwd -b /mosquitto/config/passwd edge02 'MotDePasseSolide'
docker compose restart mosquitto
```

Puis ajouter le bloc `user edge02` correspondant dans `acl.template` et relancer `./init_mosquitto.sh`.

## 4. Tests de sécurité à capturer (preuves E5)

```bash
# a) Accès anonyme refusé
docker exec fog-mosquitto mosquitto_pub -h localhost -t test -m x
# attendu : Connection error: Connection Refused: not authorised.

# b) Mauvais mot de passe refusé
docker exec fog-mosquitto mosquitto_pub -h localhost -u edge -P faux -t test -m x
# attendu : Connection error: Connection Refused: not authorised.

# c) ACL : le compte edge ne peut pas usurper le score du Fog
docker exec fog-mosquitto mosquitto_pub -h localhost -u edge -P "$MQTT_EDGE_PASSWORD" \
  -t m2i2a/equipe03/fog/pompe01/sante -m '{"pirate":1}'
# la commande ne signale pas d'erreur (MQTT 3.1.1), mais le message n'apparaît JAMAIS
# dans mosquitto_sub (compte admin) : c'est la preuve que l'ACL l'a bloqué.

# d) API Cloud sans clé
curl -s -X POST http://localhost:8000/api/mesures -H 'Content-Type: application/json' \
  -d '{"fog_uid":"x","device":"p","mesure":{}}'
# attendu : {"detail":"Clé d'API absente ou invalide"}
```

## 5. Étape suivante (Jalon 3) : chiffrement TLS

Le lien Wokwi → `broker.emqx.io:1883` n'est ni chiffré ni authentifié : c'est une limite assumée de l'option A (annexe F.4), à déclarer dans l'encadré « Limites de la simulation ». Deux pistes pour la lever :

1. **Option B (recommandée pour l'Edge Wokwi)** : broker hébergé gratuit (HiveMQ Cloud ou EMQX Serverless) avec identifiants et TLS sur le port 8883. Dans le firmware : `WiFiClientSecure` + `setCACert(<certificat de l'autorité>)`, identifiants lus depuis un fichier `secrets.h` non publié (fourni dans le ZIP, jamais dans le lien Wokwi public). Le pont Mosquitto se configure alors avec `bridge_cafile`, `remote_username`, `remote_password` et le port 8883.
2. **TLS sur le Mosquitto local** : écouteur supplémentaire

```
listener 8883
cafile   /mosquitto/config/certs/ca.crt
certfile /mosquitto/config/certs/server.crt
keyfile  /mosquitto/config/certs/server.key
require_certificate false
```

Les certificats d'essai se génèrent avec OpenSSL (autorité de certification locale). Les clés privées ne sont jamais commitées.
